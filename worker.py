# worker.py
import os, io, uuid, numpy as np, requests, traceback
from PIL import Image
from dotenv import load_dotenv
from supabase import create_client
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService, Sampler
from your_protocol_utils import * # Import all functions

load_dotenv()

# Use Service Role Key for full access needed by worker
supabase_admin = create_client(os.environ.get("SUPABASE_URL"), os.environ.get("SUPABASE_SERVICE_ROLE_KEY"))
service = QiskitRuntimeService(channel="ibm_cloud", token=os.environ.get("IBM_QUANTUM_TOKEN"))

def run_quantum_transmission(transmission_id: str):
    print(f"Worker picking up job: {transmission_id}")
    try:
        # 1. Fetch job details & update status to RUNNING
        job = supabase_admin.table('transmissions').select("*").eq('id', transmission_id).single().execute().data
        if not job:
            print(f"Error: Transmission ID {transmission_id} not found.")
            return
        supabase_admin.table('transmissions').update({"status": "RUNNING"}).eq('id', transmission_id).execute()
        print(f"Status updated to RUNNING for job: {transmission_id}")

        # 2. Download original image
        response = requests.get(job['original_image_url'])
        response.raise_for_status() # Raise error for bad responses (4xx or 5xx)
        orig=Image.open(io.BytesIO(response.content)).convert("RGB").resize((16,16),Image.Resampling.NEAREST)
        print("Image downloaded and resized.")

        # 3. Prepare Image & Quantum Data (using your run.py logic)
        pq=orig.quantize(colors=16,method=Image.MEDIANCUT,dither=Image.Dither.NONE)
        raw_palette=pq.getpalette()
        if raw_palette is None: raise ValueError("Image has no palette.")
        num_colors=len(raw_palette)//3; pal=np.array(raw_palette).reshape(num_colors,3)
        if num_colors<16: pal=np.vstack([pal,np.zeros((16-num_colors,3),dtype=np.uint8)])
        idx=np.array(pq,dtype=np.uint8)

        pal_ord,idx_ord = reorder_palette_and_indices(pal,idx)
        ideal=pal_ord[idx_ord]

        K, R, shots, backend_name = 6, 2, job['shots_used'], job['backend_used']
        gray=np.array([bin_to_gray4(v) for v in idx_ord.flatten()],dtype=np.uint8)
        symbols=[val_to_bits4(v) for v in gray]; N=len(symbols)

        pkts=cal_packets(K); data_ids=[]
        for i in range(0,N,K):
            chunk=symbols[i:i+K]; ids2=list(range(i,min(i+K,N)))
            if len(chunk)<K: chunk+=["0000"]*(K-len(chunk)); ids2+=[None]*(K-len(ids2))
            for _ in range(R): pkts.append(packet(chunk)); data_ids.append(ids2) # Append R times
        print(f"Prepared {len(pkts)} circuits (K={K}, R={R}).")

        # 4. Submit Job to IBM Quantum
        backend = service.backend(backend_name)
        # Use the stable Sampler(mode=backend) from your notebook
        sampler = Sampler(mode=backend)
        print(f"Using backend: {backend_name}. Submitting job...")

        # Transpile using the backend
        pm = generate_preset_pass_manager(optimization_level=3, backend=backend)
        transpiled = pm.run(pkts)
        print("Transpilation complete.")

        job_ibm = sampler.run(transpiled, shots=int(shots))
        supabase_admin.table('transmissions').update({"ibm_job_id":job_ibm.job_id()}).eq('id',transmission_id).execute()
        print(f"Job `{job_ibm.job_id()}` submitted. Awaiting results...")
        res=job_ibm.result()
        print("Job result received.")

        # 5. Decode Results
        cal1_counts,cal2_counts=get_counts(res[0]),get_counts(res[1])
        if not cal1_counts or not cal2_counts:
             print("Warning: Calibration counts missing or empty. Using default mitigation.")
             perm, M02i, M13i = (0, 1, 2, 3), np.eye(4), np.eye(4) # Fallback
        else:
             perm, M02i, M13i = learn_perm_and_mats_two([cal1_counts, cal2_counts], K)
        print(f"Learned permutation: {perm}")

        pubs=res[2:]; groups=[]; j=0
        while j<len(pubs): groups.append([get_counts(pubs[j+i]) for i in range(R)]); j+=R # Group results by R

        dec=np.zeros(N,int)
        for g_idx, g in enumerate(groups): # Iterate through grouped results
            ids2 = data_ids[g_idx * R] # Get pixel IDs for this group (careful with indexing)
            for r_idx,pid in enumerate(ids2): # Decode each round within the packet
                if pid is not None:
                    # Filter out empty counts within the group for robustness
                    valid_counts_in_group = [counts for counts in g if counts]
                    if valid_counts_in_group:
                        s4 = decode_fused(valid_counts_in_group, r_idx, perm, M02i, M13i, K)
                        dec[pid] = int(s4, 2)
                    else:
                        print(f"Warning: No valid counts for pixel {pid} in round {r_idx}")
                        dec[pid] = 0 # Assign default value if no counts

        dec_idx=np.vectorize(gray_to_bin4)(dec).reshape(16,16); recon=pal_ord[dec_idx]
        print("Decoding complete.")

        # 6. Calculate Metrics and Save Final Image
        metrics={"psnr":f"{psnr(ideal,recon):.2f} dB","ssim":f"{safe_ssim(ideal,recon):.3f}"}
        rec=Image.fromarray(recon.astype(np.uint8)); buf=io.BytesIO(); rec.save(buf,"PNG"); rname=f"rec_{uuid.uuid4()}.png"

        # Use admin client for storage upload
        supabase_admin.storage.from_("images").upload(file=buf.getvalue(),path=rname,file_options={"content-type":"image/png"})
        rec_url=supabase_admin.storage.from_("images").get_public_url(rname)

        # 7. Update Status to COMPLETED
        supabase_admin.table('transmissions').update({"status":"COMPLETED","metrics":metrics,"reconstructed_image_url":rec_url}).eq('id',transmission_id).execute()
        print(f"✅ Transmission {transmission_id} completed successfully.")

    except Exception as e:
        print(f"❌ Error processing job {transmission_id}: {e}")
        traceback.print_exc() # Print detailed traceback for debugging
        # Update status to FAILED using admin client
        try:
            supabase_admin.table('transmissions').update({"status":"FAILED"}).eq('id',transmission_id).execute()
        except Exception as db_e:
            print(f"Error updating status to FAILED for job {transmission_id}: {db_e}")