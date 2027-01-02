"""Replay every hetero W1 schedule (teccl/examples/hetero_case1_w1_gen.py, hetero_case2_w1_gen.py) and
check it, from the JSON alone: no teccl import, link rates typed in from section 2 of
teccl/docs/hetero_case1_design.md and teccl/docs/hetero_case2_design.md.

    python teccl/examples/hetero_case1_w1_check.py [1a 1b 1c 2a]   (repo root; default Case 1; exit 1
                                                                    on any problem)

AllGatherV: every GPU receives every chunk exactly once, no GPU sends a chunk before it has it.
ReduceScatterV: each shard, evaluated symbolically, sums every GPU's value exactly once at its owner,
and no GPU forwards a partial before its inputs land. Both: every hop is a real link, no link is over
its rate in any epoch, copies / merges happen only at the switches the run allows, and the finish
time is the last landing. `lb` is the fluid bound on the REQUESTED bytes (a host's NICs in or out, or
one GPU's links in); `netGB` counts every network link's bytes, both directions.
"""
import collections
import json
import math
import os
import sys

HW={"1a":((450,50),(900,50)),"1b":((450,50),(900,100)),"1c":((300,25),(450,50)),"2a":((450,50),(900,50))}   # (nvlink,nic) old,new GB/s
B={"1a":(80,180),"1b":(141,288),"1c":(80,80),"2a":(80,186)}
SIZES={"1a":(8,8,8,8),"1b":(8,8,8,8),"1c":(8,8,8,8),"2a":(8,8,4,4)}   # GPUs per host; hosts 0-1 old, 2-3 new
def host_of(s): return [h for h,k in enumerate(SIZES[s]) for _ in range(k)]
def links(s,net):
    c={}; host=host_of(s); G=len(host); N=G+4                     # GPUs, NVSwitches, network switches
    def l(u,v,b): c[(u,v)]=b; c[(v,u)]=b
    for g in range(G):
        nv,nic=HW[s][host[g]>1]; l(g,G+host[g],nv); l(g,N if net=="n1" or host[g]<2 else N+1,nic)
    if net!="n1":
        for leaf,hosts in ((N,(0,1)),(N+1,(2,3))):                 # a cable per NIC, half that at 2:1
            nics=sum(SIZES[s][h] for h in hosts); l(leaf,N+2,nics//(1 if net=="n2" else 2)*HW[s][leaf>N][1])
    return c
def edges(path): return list(zip(path,path[1:]))
def check(s,net,name,kind,may):          # may = switches allowed to copy / merge
    d=json.load(open(f"Schedules/{name}.json")); cap=links(s,net); P=[]
    host=host_of(s); G=len(host); N=G+4; NVSW=set(range(G,N)); K=SIZES[s]
    dt=d["1-Epoch_Duration"]; cs=d["9-Chunk_Size"]; req=[0]*G
    for t in d["12-Demand"]["transfers"]: req[t["src" if kind=="ag" else "dst"]]+=t["bytes"]
    o,n=B[s]; tot=sum(k*(n if h>1 else o) for h,k in enumerate(K))
    for g,b in enumerate(req):                       # requested bytes are the HBM split of 1.71 GB
        if abs(b-1.71e9*(n if host[g]>1 else o)/tot)>2e-3*b: P.append(f"bytes of rank {g}: {b}")
    cnt=[math.ceil(b/(cs*1e9)-1e-6) for b in req]
    ids={(g,c) for g in range(G) for c in range(cnt[g])}
    load=collections.defaultdict(float); netbytes=0.0; nbr=0; relays=0; last=0; lastnet=0
    if kind=="ag":
        R=d["10-Sends"]; have={(x,x[0]):0 for x in ids}; got=collections.Counter()
        for r in sorted(R,key=lambda r:r["epoch"]):
            x=(r["from"],r["chunk"]); u=r["sender"]; E=set(); outs=collections.defaultdict(set)
            if x not in ids: P.append(f"unknown chunk {x}")
            if have.get((x,u),1e9)>r["epoch"]: P.append(f"{u} sends {x} at {r['epoch']} before having it")
            for b in r["branches"]:
                p=[u]+list(b["via"])+[b["to"]]
                for e in edges(p):
                    if e not in cap: P.append(f"no link {e}")
                    E.add(e); outs[e[0]].add(e[1])
                if b["ready"]<r["epoch"]+r["span"]: P.append("lands too early")
                k=(x,b["to"]); got[k]+=1; have[k]=min(have.get(k,1e9),b["ready"]); last=max(last,b["ready"])
                if host[b["to"]]!=host[u]: lastnet=max(lastnet,b["ready"])
            for v,w in outs.items():
                if len(w)>1:
                    nbr+=1
                    if v not in may: P.append(f"copy at {v}")
            for e in E:
                for t in range(r["epoch"],r["epoch"]+r["span"]): load[e,t]+=r["volume"]/r["span"]
                if max(e)>=N: netbytes+=r["volume"]*cs
            if any(set(b["via"])-NVSW for b in r["branches"]) and host[u]!=host[x[0]]: relays+=1
        for x in ids:
            for g in range(G):
                if g!=x[0] and got[(x,g)]!=1: P.append(f"{g} receives {x} {got[(x,g)]} times")
    else:
        R=d["11-Reduces"]; into=collections.defaultdict(list); sent={}
        for r in R:
            x=(r["from"],r["chunk"]); E=set(); ins=collections.defaultdict(set); into[x,r["receiver"]].append(r); last=max(last,r["ready"])
            for l in r["legs"]:
                if (x,l["from"]) in sent: P.append(f"{l['from']} streams {x} twice")
                sent[x,l["from"]]=l["epoch"]
                if l["epoch"]<0 or l["epoch"]+r["span"]>r["ready"]: P.append("leg timing")
                for e in edges([l["from"]]+list(l["via"])+[r["receiver"]]):
                    if e not in cap: P.append(f"no link {e}")
                    E.add(e); ins[e[1]].add(e[0])
            t0=r["legs"][0]["epoch"]
            if any(l["epoch"]!=t0 for l in r["legs"]): P.append("legs of one merge start apart")
            for v,w in ins.items():
                if len(w)>1:
                    nbr+=1
                    if v not in may: P.append(f"merge at {v}")
            for e in E:
                for t in range(t0,t0+r["span"]): load[e,t]+=r["volume"]/r["span"]
                if max(e)>=N: netbytes+=r["volume"]*cs
            if any(set(l["via"])-NVSW for l in r["legs"]) and host[r["receiver"]]!=host[x[0]]: relays+=1
        for (x,v),t in sent.items():
            for r in into[x,v]:
                if r["ready"]>t: P.append(f"{v} forwards {x} before its inputs land")
        for x in ids:                                  # evaluate the sum at the owner
            val=collections.Counter(); st=[x[0]]; steps=0
            while st and steps<500:
                v=st.pop(); val[v]+=1; steps+=1
                for r in into[x,v]: st+= [l["from"] for l in r["legs"]]
            if val!=collections.Counter(range(G)): P.append(f"shard {x} sums wrong")
    peak=collections.defaultdict(float); used=collections.defaultdict(float)
    for (e,t),v in load.items():
        f=v*cs/(cap[e]*dt); used[e]+=v*cs
        if f>1+1e-6: P.append(f"link {e} at {f:.3f}x in epoch {t}")
    T=d["4-Collective_Finish_Time"]
    if abs(T-last*dt)>1e-9: P.append(f"finish {T} != last landing {last*dt}")
    util=lambda sel: max((used[e]/(cap[e]*T) for e in used if sel(e)),default=0)
    # fluid lower bound on REQUESTED bytes: host cut and GPU cut
    H=[sum(b for g,b in enumerate(req) if host[g]==h) for h in range(4)]; S=sum(req)
    hb=[(S-H[h])/1e9/(K[h]*HW[s][h>1][1]) for h in range(4)]; eg=[H[h]/1e9/(K[h]*HW[s][h>1][1]) for h in range(4)]
    gb=[(S-req[g])/1e9/sum(HW[s][host[g]>1]) for g in range(G)]
    lb=max(hb+eg+gb); egn=max(3*H[h]/1e9/(K[h]*HW[s][h>1][1]) for h in range(4))
    return dict(name=name,ms=T*1e3,lb=lb*1e3,ratio=T/lb,direct_egress=egn*1e3,epochs=d["3-Epochs_Required"],dt=dt*1e3,lastnet=lastnet*dt*1e3,branch=nbr,relays=relays,netGB=netbytes,
        nic=util(lambda e:e[0]<G and e[1]>=N or e[1]<G and e[0]>=N),spine=util(lambda e:min(e)>=N),nvl=util(lambda e:max(e)<N),solve=d.get("Solver_Time"),chunk=cs*1e3,pad=sum(cnt)*cs*1e9/S-1,records=len(R),problems=P)
if __name__=="__main__":
    out=[]; todo=sys.argv[1:] or ["1a","1b","1c"]
    for m in ("hierarchical","flat"):
        for s in todo:
            for n in ("n1","n2","n2t"):
                N=sum(SIZES[s])+4; sw={N} if n=="n1" else {N,N+1,N+2}
                for kind,suf,may in (("ag","allgatherv_milp",sw),("ag","allgatherv_milp_nocopy",set()),("rs","reduce_scatterv_innet_reversed",sw),("rs","reduce_scatterv_gpu_reversed",set())):
                    nm=f"hetero_case{s[0]}_{s[1]}_{n}_{m}_w1_{suf}"+("_flat" if m[0]=="h" and kind=="ag" else "")
                    if not os.path.exists(f"Schedules/{nm}.json"): print("MISSING",nm); continue
                    r=check(s,n,nm,kind,may); r.update(s=s,n=n,m=m,kind=kind,innet=bool(may)); out.append(r)
                    print(f"{s} {n:3} {m[:4]} {kind} {'innet' if may else 'gpu  '} {r['ms']:7.4f} ms  lb {r['lb']:.4f} x{r['ratio']:.3f} ep {r['epochs']} net-done {r['lastnet']:.3f} br {r['branch']:4} relay {r['relays']:4} netGB {r['netGB']:.2f} util nic {r['nic']:.2f} spine {r['spine']:.2f} nvl {r['nvl']:.2f} solve {r['solve']:.1f} PROBLEMS {len(r['problems'])} {r['problems'][:2]}")
    sys.exit(any(r["problems"] for r in out))
