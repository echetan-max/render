# your_protocol_utils.py
import numpy as np
import itertools
from PIL import Image
from qiskit import QuantumCircuit
from skimage.metrics import structural_similarity as ssim

def psnr(a, b):
    a,b = a.astype(np.float32), b.astype(np.float32)
    mse = np.mean((a-b)**2)
    return 99.0 if mse==0 else 20*np.log10(255.0/np.sqrt(mse))

def safe_ssim(a,b):
    try: return ssim(a,b,channel_axis=2,data_range=255)
    except: return ssim(a,b,multichannel=True,data_range=255)

def bin_to_gray4(x): return x ^ (x>>1)
def gray_to_bin4(x):
    g=x; g^=(g>>1); g^=(g>>2); g^=(g>>4); return g&0xF
def val_to_bits2(v): return format(int(v)&0x3,"02b")
def val_to_bits4(v): return format(int(v)&0xF,"04b")

def rgb_to_lab(rgb_arr):
    im = Image.fromarray(rgb_arr.reshape(1,-1,3).astype(np.uint8),"RGB")
    return np.array(im.convert("LAB")).reshape(-1,3).astype(np.float32)

def nn_order_lab(pal):
    lab=rgb_to_lab(pal); n=len(lab)
    unv=set(range(n)); path=[0]; unv.remove(0)
    while unv:
        last=path[-1]
        nxt=min(unv,key=lambda i:np.linalg.norm(lab[last]-lab[i]))
        path.append(nxt); unv.remove(nxt)
    return path

def reorder_palette_and_indices(pal,idx):
    # Ensure palette has 16 colors before ordering
    if len(pal) < 16:
        padding = np.zeros((16 - len(pal), 3), dtype=pal.dtype)
        pal = np.vstack([pal, padding])

    perm=nn_order_lab(pal) # Now perm is always length 16
    inv=np.zeros(16,int)
    for new,old in enumerate(perm): inv[old]=new
    return pal[perm],inv[idx] # idx should already be within 0-15 range

def packet(bits4_list):
    K=len(bits4_list); qc=QuantumCircuit(4,4*K)
    for r,b4 in enumerate(bits4_list):
        qc.h(0); qc.cx(0,2); qc.h(1); qc.cx(1,3)
        def enc(aq,b2):
            if b2=="01": qc.z(aq)
            elif b2=="10": qc.x(aq)
            elif b2=="11": qc.x(aq); qc.z(aq)
        enc(0,b4[:2]); enc(1,b4[2:])
        qc.cx(0,2); qc.h(0); qc.cx(1,3); qc.h(1); qc.measure([0,2,1,3],[4*r+i for i in range(4)])
        if r<K-1: qc.reset(range(4))
    return qc

def cal_packets(K):
    p1=["0000","0101","1010","1111"][:min(K,4)]+(["0000"]*max(0,K-4))
    p2=["0011","1100","0110","1001"][:min(K,4)]+(["0011"]*max(0,K-4))
    return [packet(p1),packet(p2)]

def get_counts(pub):
    try: return pub.get_counts()
    except:
        if hasattr(pub,"quasi_dists"):
            q=pub.quasi_dists[0]; s=pub.metadata[0].get("shots",1); n=pub.metadata[0].get("num_clbits",0)
            return {f"{k:0{n}b}":int(v*s) for k,v in q.items()}
    return {}

def probs_round(counts,r,perm,K):
    if not counts: return np.ones(4)/4,np.ones(4)/4
    p02,p13,C=np.zeros(4),np.zeros(4),4*K
    for bs,c in counts.items():
        # Ensure bitstring has correct length (handle potential hex from older results)
        if isinstance(bs, int): bs = f'{bs:0{C}b}'
        if len(bs) < C: bs = bs.zfill(C)

        s=bs[C-4*(r+1):C-4*r]
        if len(s)!=4: continue
        try:
             a0,b0,a1,b1=int(s[3-perm[0]]),int(s[3-perm[1]]),int(s[3-perm[2]]),int(s[3-perm[3]])
             p02[(a0<<1)|b0]+=c; p13[(a1<<1)|b1]+=c
        except (IndexError, ValueError):
             # Handle malformed bitstring segment if necessary
             print(f"Warning: Skipping malformed bitstring segment '{s}' in round {r}")
             continue
    tot=sum(counts.values())
    return (p02/tot,p13/tot) if tot>0 else (np.ones(4)/4,np.ones(4)/4)

def learn_perm_and_mats_two(counts_list,K,lam=1e-3):
    rel,best=[0,1,2,3],(-1e9,None,None,None); cal_targets = [[0,1,2,3], [3,0,2,1]] # Targets for the two cal packets
    for perm in itertools.permutations(rel,4):
        M02,M13=np.zeros((4,4)),np.zeros((4,4))
        num_valid_packets = 0
        for cal_idx,c in enumerate(counts_list): # Iterate through results of cal_packets
             if not c: continue # Skip if counts are empty
             num_valid_packets += 1
             for r in range(min(4,K)): # Only first 4 rounds of cal packets are unique
                 p02,p13=probs_round(c,r,perm,K)
                 target_idx = cal_targets[cal_idx][r] # Use predefined target index
                 M02[:,target_idx]+=p02; M13[:,target_idx]+=p13
        if num_valid_packets == 0: continue # Avoid division by zero
        M02/=num_valid_packets; M13/=num_valid_packets # Average over the valid cal packets
        sc=np.trace(M02)+np.trace(M13)
        if sc>best[0]: best=(sc,perm,M02,M13)
    _,perm,M02,M13=best
    # Check if M02 or M13 are still zeros (e.g., if cal job failed completely)
    if np.all(M02 == 0) or np.all(M13 == 0):
        print("Warning: Calibration matrices are zero, mitigation might fail.")
        # Return identity inverses to avoid crashing, although results will be unmitigated
        return perm, np.eye(4), np.eye(4)
    return perm,np.linalg.pinv(M02+lam*np.eye(4)),np.linalg.pinv(M13+lam*np.eye(4))


def posterior(counts,r,perm,M02i,M13i,K):
    p02,p13=probs_round(counts,r,perm,K); q02,q13=np.clip(M02i@p02,0,1),np.clip(M13i@p13,0,1)
    if q02.sum()>0: q02/=q02.sum()
    else: q02 = np.ones(4)/4 # Uniform if sum is zero
    if q13.sum()>0: q13/=q13.sum()
    else: q13 = np.ones(4)/4 # Uniform if sum is zero
    return q02,q13

def fuse(posts):
    # Handle potential empty lists or lists with zero probabilities
    valid_posts = [p for p in posts if p is not None and np.any(p > 1e-12)]
    if not valid_posts: return np.ones_like(posts[0])/len(posts[0]) if posts else np.ones(4)/4

    logp = np.sum([np.log(np.clip(p, 1e-12, 1.0)) for p in valid_posts], axis=0)
    p = np.exp(logp - np.max(logp));
    # Avoid division by zero if all fused probabilities become zero
    p_sum = p.sum()
    return p/p_sum if p_sum > 0 else np.ones_like(p)/len(p)

def decode_fused(groups,r,perm,M02i,M13i,K):
    # groups = list of counts dicts for this packet from R redundant runs
    posteriors = [posterior(g,r,perm,M02i,M13i,K) for g in groups if g] # Filter empty counts
    if not posteriors: return "0000" # Default if no valid counts

    q02_posts, q13_posts = zip(*posteriors)
    q02,q13=fuse(q02_posts),fuse(q13_posts)
    s02,s13=int(np.argmax(q02)),int(np.argmax(q13))
    return f"{val_to_bits2(s13)}{val_to_bits2(s02)}"