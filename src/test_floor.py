"""Exact form of Theorem 10: onset uniform on R consecutive steps, alarms >= k+1 apart and independent of the onset, each alarm covers W<=k+1 onsets.
Largest number of covered onsets = floor(R/(k+1))*W + min(W, R mod (k+1)). Checked against dynamic programming over every alarm sequence."""
import numpy as np
def best(R,W,k):
    # alarm at position a covers onsets a..a+W-1 (clipped to 0..R-1); f[a]=max cover using alarms at positions >=a
    lo=-(W-1); f={}
    for a in range(R+k+2,lo-1,-1):
        if a>R-1: f[a]=0; continue
        c=min(a+W-1,R-1)-max(a,0)+1; f[a]=max(f[a+1],c+f.get(a+k+1,0))
    return f[lo]
n=0
for W in range(1,9):
    for k in range(W-1,20):
        for R in range(1,90):
            assert best(R,W,k)==(R//(k+1))*W+min(W,R%(k+1)),(R,W,k); n+=1
print('exact floor formula holds in',n,'cases; at R=M(k+1) the miss floor is exactly 1-W/(k+1)')
