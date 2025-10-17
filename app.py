# app.py
import os, uuid, random, coolname
from dotenv import load_dotenv
from flask import Flask, request, jsonify
from flask_cors import CORS
from supabase import create_client, Client
from redis import Redis, from_url as redis_from_url
from rq import Queue

load_dotenv()
app = Flask(__name__)
# Allow requests from your frontend (adjust origin for deployment)
CORS(app, origins=["http://localhost:3000", "http://127.0.0.1:3000"]) # Allow local dev

# --- Redis Connection (Handles Render URL or local) ---
redis_url = os.environ.get('REDIS_URL')
if redis_url:
    redis_conn = redis_from_url(redis_url)
else:
    # Fallback to host/port for local testing
    redis_host = os.environ.get('REDIS_HOST', 'localhost')
    redis_port = int(os.environ.get('REDIS_PORT', 6379))
    redis_conn = Redis(host=redis_host, port=redis_port)
q = Queue(connection=redis_conn)

# --- Supabase Clients ---
# Public key client for actions triggered directly by user requests
supabase: Client = create_client(os.environ.get("SUPABASE_URL"), os.environ.get("SUPABASE_KEY"))
# Service Role Key client for admin actions (bypasses RLS)
supabase_admin: Client = create_client(os.environ.get("SUPABASE_URL"), os.environ.get("SUPABASE_SERVICE_ROLE_KEY"))

@app.route("/")
def home():
    return "<h1>Q-MSG Backend is Running</h1>"

@app.route("/api/signup", methods=["POST"])
def signup():
    try:
        data = request.get_json()
        email = data.get('email')
        password = data.get('password')
        if not email or not password:
            return jsonify({"error": "Email and password required"}), 400

        # Use the standard client to create the auth user
        res = supabase.auth.sign_up({"email": email, "password": password})

        if res.user:
            code=f"QIM-{uuid.uuid4().hex[:6].upper()}"
            # Use ADMIN client to insert into profiles, bypassing RLS
            supabase_admin.table('profiles').insert({"id":res.user.id,"email":res.user.email,"sharing_code":code}).execute()
            return jsonify({"message": f"User created! Please login.", "user_id": res.user.id}), 201
        else:
            # Handle potential errors from Supabase signup response
             return jsonify({"error": "Supabase signup failed", "details": str(res)}), 500
    except Exception as e:
         # Check if the error is due to an existing user
        if "User already registered" in str(e):
            return jsonify({"error": "Email already exists. Please login."}), 409
        app.logger.error(f"Signup error: {e}") # Log the error
        return jsonify({"error": f"An unexpected error occurred: {e}"}), 500

@app.route("/api/login", methods=["POST"])
def login():
    try:
        data = request.get_json()
        email = data.get('email')
        password = data.get('password')
        if not email or not password:
            return jsonify({"error": "Email and password required"}), 400

        res = supabase.auth.sign_in_with_password({"email": email, "password": password})

        # Fetch profile using ADMIN client to get sharing code
        profile = supabase_admin.table('profiles').select("sharing_code").eq('id', res.user.id).single().execute().data
        session_data = res.session.dict() # Convert Session object to dict

        # Add sharing code to the user object within the session data
        if profile and 'user' in session_data:
            session_data['user']['sharing_code'] = profile.get('sharing_code')

        return jsonify({"message": "Login successful!", "session": session_data}), 200
    except Exception as e:
        app.logger.error(f"Login error: {e}") # Log the error
        if "Invalid login credentials" in str(e):
             return jsonify({"error": "Invalid login credentials"}), 401
        return jsonify({"error": f"An unexpected error occurred: {e}"}), 500

@app.route("/api/transmit", methods=["POST"])
def transmit():
    try:
        auth_header = request.headers.get('Authorization')
        if not auth_header or not auth_header.startswith("Bearer "):
            return jsonify({"error": "Authorization token is missing"}), 401
        token = auth_header.split(" ")[1]

        # Verify token using the standard client
        user_res = supabase.auth.get_user(token)
        if not user_res.user:
             return jsonify({"error": "Invalid or expired token"}), 401
        sender_id = user_res.user.id

        # --- Get data from form ---
        image_file = request.files.get('image')
        recipient_code = request.form.get('recipient_code')
        backend_name = request.form.get('backend')
        shots = request.form.get('shots')

        if not all([image_file, recipient_code, backend_name, shots]):
             return jsonify({"error": "Missing required form fields (image, recipient_code, backend, shots)"}), 400
        try:
             shots = int(shots)
        except ValueError:
             return jsonify({"error": "Shots must be an integer"}), 400

        # --- Validate receiver code using ADMIN client ---
        code_to_check = recipient_code.strip()
        recipient_check = supabase_admin.table("profiles").select("id", count="exact").ilike("sharing_code", code_to_check).execute()
        if recipient_check.count == 0:
            return jsonify({"error": f"Recipient code `{code_to_check}` not found."}), 404

        # --- Upload image using ADMIN client ---
        file_name = f"{uuid.uuid4()}{os.path.splitext(image_file.filename)[1]}"
        try:
            # Ensure the file pointer is at the beginning
            image_file.seek(0)
            upload_response = supabase_admin.storage.from_("images").upload(
                 file=image_file.read(),
                 path=file_name,
                 file_options={"content-type": image_file.content_type}
            )
            # Check for upload errors explicitly
            if upload_response.status_code != 200:
                try:
                    error_details = upload_response.json()
                    raise Exception(f"Storage upload failed: {error_details.get('message', 'Unknown error')}")
                except: # Handle cases where response might not be JSON
                    raise Exception(f"Storage upload failed with status code {upload_response.status_code}")

            image_url = supabase_admin.storage.from_("images").get_public_url(file_name)
        except Exception as upload_err:
             app.logger.error(f"Storage upload error: {upload_err}")
             return jsonify({"error": f"Failed to upload image: {upload_err}"}), 500


        # --- Create transmission record using ADMIN client ---
        new_tx = {"sender_id":sender_id, "receiver_sharing_code":code_to_check, "backend_used":backend_name, "shots_used":shots, "original_image_url":image_url, "status":"PENDING"}
        res = supabase_admin.table('transmissions').insert(new_tx).execute()
        if not res.data:
             # Attempt to capture the specific error if insertion fails
             error_detail = res.error.message if res.error else "Unknown database error"
             raise Exception(f"Failed to insert transmission record: {error_detail}")
        transmission_id = res.data[0]['id']

        # --- Enqueue job ---
        q.enqueue('worker.run_quantum_transmission', transmission_id, job_timeout='2h') # Increased timeout
        return jsonify({"message": "Transmission queued successfully!", "transmission_id": transmission_id}), 202

    except Exception as e:
        app.logger.error(f"Transmit error: {e}") # Log the error
        # Provide a more generic error to the user for security
        return jsonify({"error": "An unexpected error occurred during transmission."}), 500


@app.route("/api/messages", methods=["GET"])
def get_messages():
    try:
        auth_header = request.headers.get('Authorization')
        if not auth_header or not auth_header.startswith("Bearer "):
            return jsonify({"error": "Authorization token is missing"}), 401
        token = auth_header.split(" ")[1]

        # Verify token using standard client
        user_res = supabase.auth.get_user(token)
        if not user_res.user:
             return jsonify({"error": "Invalid or expired token"}), 401
        user_id = user_res.user.id

        folder = request.args.get('folder', 'inbox')

        # Use ADMIN client to fetch data, but apply user-specific filters
        profile = supabase_admin.table('profiles').select("sharing_code").eq('id', user_id).single().execute().data
        sharing_code = profile.get('sharing_code') if profile else None

        query = supabase_admin.table('transmissions')
        if folder == 'inbox' and sharing_code:
            query = query.select("*, sender:sender_id(email)").eq('receiver_sharing_code', sharing_code) # RLS handles SELECT for users
        elif folder == 'sent':
            query = query.select("*").eq('sender_id', user_id) # RLS handles SELECT for users
        else:
             return jsonify([])

        # Filter by status if needed, e.g., only show COMPLETED in inbox
        if folder == 'inbox':
             query = query.eq('status', 'COMPLETED')

        messages = query.order('created_at', desc=True).execute().data
        return jsonify(messages or [])

    except Exception as e:
        app.logger.error(f"Get messages error: {e}") # Log the error
        return jsonify({"error": "An unexpected error occurred while fetching messages."}), 500

if __name__ == '__main__':
    # Use 0.0.0.0 to make it accessible on your network for testing from other devices if needed
    # debug=True automatically reloads on code changes
    app.run(host='0.0.0.0', port=5000, debug=True)