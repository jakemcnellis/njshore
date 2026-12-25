// Priority flood with a bucket queue: the lowest water level (cm) at which every cell is reached from the seeds.
// z: ground (cm). block: 1 = wall. seeds: cells reached at level LMIN. drains: extra seeds that open at their own level.
// stopbelow: if use_stop, flooding does not pass through cells lower than this on stop-marked cells (bay water for the sea fill).
// T: level (cm) or 32767. lab: 1 over land, 2 through a drain. from: index of the drain the water came up (or -1).
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

int flood(const int16_t *z, const uint8_t *block, const uint8_t *stop, int H, int W, const int64_t *seeds, int64_t ns,
          const int64_t *dcell, const int16_t *dlev, int64_t nd, int lmin, int lmax, int16_t *T, uint8_t *lab, int32_t *from) {
    int64_t N = (int64_t)H * W; int nb = lmax - lmin + 1;
    int32_t *next = (int32_t *)malloc(N * sizeof(int32_t)), *head = (int32_t *)malloc(nb * sizeof(int32_t));
    int32_t *dn = nd ? (int32_t *)malloc(nd * sizeof(int32_t)) : 0, *dh = (int32_t *)malloc(nb * sizeof(int32_t));
    if (!next || !head || !dh) return 1;
    memset(head, 255, nb * sizeof(int32_t)); memset(dh, 255, nb * sizeof(int32_t));
    for (int64_t i = 0; i < N; i++) { T[i] = 32767; lab[i] = 0; if (from) from[i] = -1; }
    for (int64_t k = 0; k < ns; k++) { int64_t c = seeds[k]; if (block[c] || T[c] != 32767) continue; T[c] = lmin; lab[c] = 1; next[c] = head[0]; head[0] = (int32_t)c; }
    for (int64_t k = 0; k < nd; k++) { int b = dlev[k] - lmin; if (b < 0) b = 0; if (b >= nb) continue; dn[k] = dh[b]; dh[b] = (int32_t)k; }
    static const int dr[8] = {-1, 1, 0, 0, -1, -1, 1, 1}, dc[8] = {0, 0, -1, 1, -1, 1, -1, 1};
    for (int b = 0; b < nb; b++) {
        int L = b + lmin;
        for (int32_t k = dh[b]; k >= 0; k = dn[k]) {           // drains whose grate is at this level start to back up
            int64_t c = dcell[k]; if (T[c] != 32767 || block[c]) continue;
            T[c] = L; lab[c] = 2; if (from) from[c] = k; next[c] = head[b]; head[b] = (int32_t)c;
        }
        while (head[b] >= 0) {
            int32_t c = head[b]; head[b] = next[c];
            if (stop && stop[c]) continue;                      // reached, but water does not go on from here
            int r = c / W, q = c % W;
            for (int m = 0; m < 8; m++) {
                int rr = r + dr[m], cc = q + dc[m]; if (rr < 0 || cc < 0 || rr >= H || cc >= W) continue;
                int64_t n = (int64_t)rr * W + cc; if (T[n] != 32767 || block[n]) continue;
                // a diagonal step may not cut between two wall cells
                if (m >= 4 && block[(int64_t)r * W + cc] && block[(int64_t)rr * W + q]) continue;
                int lv = z[n] > L ? z[n] : L; if (lv > lmax) continue;
                T[n] = lv; lab[n] = lab[c]; if (from) from[n] = from[c]; int nbk = lv - lmin; next[n] = head[nbk]; head[nbk] = (int32_t)n;
            }
        }
    }
    free(next); free(head); free(dh); if (dn) free(dn); return 0;
}
