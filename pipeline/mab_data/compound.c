// Water on street blocks in many possible storms at once: the bay coming up, and rain that the drains cannot take.
// Built by compound.py: gcc -O3 -march=native -fopenmp -shared -fPIC
#include <math.h>
#include <stdlib.h>
#include <string.h>

static inline float pond(const float *p, float q) {            // cm standing after q inches of undrained rain; p: 1, 2 and 4 inches (as poMix in ponds.js)
  if (q <= 0) return 0; if (q < 1) return p[0] * q; if (q < 2) return p[0] + (p[1] - p[0]) * (q - 1); if (q < 4) return p[1] + (p[2] - p[1]) * (q - 2) * .5f;
  return p[2] + (p[2] - p[1]) * fminf(q - 4, 2) * .25f;
}
static inline float tide(const float *l, float L) {            // cm of bay water on the block; l: levels that first wet it, stand 6 in and 12 in deep
  if (L < l[0]) return 0; if (L < l[1]) return 1.f + 14.24f * (L - l[0]) / fmaxf(l[1] - l[0], 1); if (L < l[2]) return 15.24f + 15.24f * (L - l[1]) / fmaxf(l[2] - l[1], 1); return 30.48f + L - l[2];
}
typedef struct { float v, w; } VW;
static int cmp(const void *a, const void *b) { float x = ((const VW *)a)->v, y = ((const VW *)b)->v; return x < y ? -1 : x > y; }
static float wq(VW *a, int n, float p) { qsort(a, n, sizeof(VW), cmp); float c = 0; for (int i = 0; i < n; i++) { c += a[i].w; if (c >= p) return a[i].v; } return a[n - 1].v; }
static inline unsigned char u8(float x) { return x <= 0 ? 0 : x >= 255 ? 255 : (unsigned char)(x + .5f); }

// nb blocks, ns storms, nt hour marks (the last nt - now of them lie ahead)
void compound(int nb, int ns, int nt, int now, int sub, int ng, const float *Wg, const float *Wo, const float *lev, int nr, const int *ri, const float *rw, const float *rain, const float *lv, const float *pd, const float *o,
              const float *cap, const float *wet, const float *w, const float *share, unsigned char *ch6, unsigned char *smid, unsigned char *dmid, float *out, int *count) {
  int nh = nt - now;
#pragma omp parallel
  {
    float *L = malloc(sizeof(float) * nt), *Lo = malloc(sizeof(float) * nt), *S = malloc(sizeof(float) * ns * nt), *D = malloc(sizeof(float) * ns * nt); VW *q = malloc(sizeof(VW) * ns); int *cn = calloc((size_t)ns * nt, sizeof(int));
#pragma omp for schedule(dynamic, 64)
    for (int b = 0; b < nb; b++) {
      const float *W = Wg + b * ng, *V = Wo + b * ng, *l = lv + b * 3, *p = pd + b * 3; float *R = out + b * 10; memset(R, 0, 40); int any = 0; float hr = 0, hw = 0; float mx[4] = {0, 0, 0, 0};
      for (int s = 0; s < ns; s++) {
        const float *A = lev + (size_t)s * nt * ng, *r = rain + (size_t)s * nt * nr; float st = 0, best = 0, bt = 0, br = 0, fsum = 0, rsum = 0; int bi = now, t12 = 0;
        for (int t = 0; t < nt; t++) { float x = 0, y = 0; for (int g = 0; g < ng; g++) { if (W[g] != 0) x += W[g] * A[t * ng + g]; if (V[g] != 0) y += V[g] * A[t * ng + g]; } L[t] = x; Lo[t] = y; }   // the water that floods the block, and the water its drains let out into
        S[s * nt] = 0; D[s * nt] = tide(l, L[0]);
        for (int t = 0; t + 1 < nt; t++) {
          float a = (rw[2 * b] * r[t * nr + ri[2 * b]] + rw[2 * b + 1] * r[t * nr + ri[2 * b + 1]]) * wet[s] / sub;
          for (int k = 0; k < sub; k++) {
            float u = (k + .5f) / sub, lk = Lo[t] + (Lo[t + 1] - Lo[t]) * u, f = 1;
            if (o[b] >= 0) { float h = o[b] + pond(p, st) - lk; f = h <= 0 ? 0 : h >= 60 ? 1 : sqrtf(h / 60); } else if (L[t] + (L[t + 1] - L[t]) * u >= l[0]) f = 0;
            st += a - cap[s] * share[b] * f / sub; if (st < 0) st = 0; if (a > 0) { fsum += f * a; rsum += a; }
          }
          float h = tide(l, L[t + 1]), d = pond(p, st), z = h > d ? h : d; S[s * nt + t + 1] = st; D[s * nt + t + 1] = z;
          if (t + 1 >= now) { if (z > best) { best = z; bi = t + 1; bt = h; br = d; } if (z >= 15.24f) cn[s * nt + t + 1]++; }
        }
        if (best >= 15.24f) { any = 1; R[0] += w[s]; if (best >= 30.48f) R[1] += w[s]; if (bt >= 15.24f && br >= 15.24f) mx[2] += w[s]; else if (bt >= 15.24f) mx[0] += w[s]; else if (rsum > 0 && fsum / rsum < .5f) mx[1] += w[s]; else mx[3] += w[s]; hr += w[s] * (bi - now); hw += w[s]; }
        q[s].v = best; q[s].w = w[s]; (void)t12;
      }
      R[2] = mx[0]; R[3] = mx[1]; R[4] = mx[2]; R[5] = mx[3]; R[6] = hw > 0 ? hr / hw : -1; { VW *z = malloc(sizeof(VW) * ns); memcpy(z, q, sizeof(VW) * ns); R[7] = wq(z, ns, .5f); R[8] = wq(z, ns, .9f); R[9] = wq(z, ns, .1f); free(z); }
      for (int t = now; t < nt; t++) {
        float c = 0, sm = 0, dm = 0; for (int s = 0; s < ns; s++) { if (D[s * nt + t] >= 15.24f) c += w[s]; if (S[s * nt + t] > sm) sm = S[s * nt + t]; if (D[s * nt + t] > dm) dm = D[s * nt + t]; } int j = b * nh + t - now; ch6[j] = u8(c * 100);
        if (sm > .02f) { for (int s = 0; s < ns; s++) { q[s].v = S[s * nt + t]; q[s].w = w[s]; } smid[j] = u8(wq(q, ns, .5f) * 20); } else smid[j] = 0;
        if (dm > 1) { for (int s = 0; s < ns; s++) { q[s].v = D[s * nt + t]; q[s].w = w[s]; } dmid[j] = u8(wq(q, ns, .5f)); } else dmid[j] = 0;
      }
      (void)any;
    }
#pragma omp critical
    for (int i = 0; i < ns * nt; i++) count[i] += cn[i];
    free(L); free(Lo); free(S); free(D); free(q); free(cn);
  }
}
