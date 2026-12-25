// Straight on from where a wave ray or a fetch line left the fine grid: how far to the next land on the regional
// coastline mask (web mercator pixels; 0 land, 1 sheltered water, 2 open ocean)? Deep water, so the line stays straight.
// in: lon, lat, compass direction (float32 x 3 per line); out: metres to land, or -1 when none within maxd.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
int main(int argc, char **argv) {
  if (argc < 12) { fprintf(stderr, "usage: mask.bin w h x0 y0 z lines.bin n maxd step out.bin\n"); return 1; }
  int W = atoi(argv[2]), H = atoi(argv[3]), z = atoi(argv[6]); double x0 = atof(argv[4]), y0 = atof(argv[5]), maxd = atof(argv[9]), step = atof(argv[10]); size_t n = strtoull(argv[8], 0, 10);
  uint8_t *M = malloc((size_t)W * H); FILE *f = fopen(argv[1], "rb"); if (fread(M, 1, (size_t)W * H, f) != (size_t)W * H) return 2; fclose(f);
  float *P = malloc(n * 12), *O = malloc(n * 4); f = fopen(argv[7], "rb"); if (fread(P, 12, n, f) != n) return 3; fclose(f);
  double N = pow(2, z) * 256;
  #pragma omp parallel for schedule(static, 4096)
  for (size_t i = 0; i < n; i++) {
    double la = P[3 * i + 1] * M_PI / 180, az = P[3 * i + 2] * M_PI / 180, X = (P[3 * i] + 180) / 360 * N - x0, Y = (1 - log(tan(la) + 1 / cos(la)) / M_PI) / 2 * N - y0;
    double s = N / (2 * M_PI * 6371000.0 * cos(la)) * step, dx = sin(az) * s, dy = -cos(az) * s, d = 0; O[i] = -1;
    while (d < maxd) { X += dx; Y += dy; d += step; int a = (int)X, b = (int)Y; if (a < 0 || b < 0 || a >= W || b >= H) break; if (M[(size_t)b * W + a] < 2) { O[i] = (float)d; break; } }
  }
  f = fopen(argv[11], "wb"); fwrite(O, 4, n, f); fclose(f); return 0;
}
