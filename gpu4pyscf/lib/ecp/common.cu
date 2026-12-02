/*
 * Copyright 2021-2025 The PySCF Developers. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*
template <int l> __device__ __host__
Cartesian<(l+1)*(l+2)/2> ang_nuc_l(double rx, double ry, double rz){
    double rxPow[l+1], ryPow[l+1], rzPow[l+1];
    rxPow[0] = ryPow[0] = rzPow[0] = 1.0;
    for (int i = 1; i <= l; i++) {
        rxPow[i] = rxPow[i - 1] * rx;
        ryPow[i] = ryPow[i - 1] * ry;
        rzPow[i] = rzPow[i - 1] * rz;
    }

    double g[(l+1)*(l+2)/2];
    int index = 0;
    for (int i = l; i >= 0; i--) {
        for (int j = l - i; j >= 0; j--) {
            int k = l - i - j;
            g[index++] = rxPow[i] * ryPow[j] * rzPow[k];
        }
    }

    double c[2*l+1];
    cart2sph(c, l, g);
    Cartesian<(l+1)*(l+2)/2> omega;
    sph2cart(omega.data, l, c);
    return omega;
}
*/

static_assert(THREADS == NGAUSS, "THREADS must match NGAUSS (256)");

template <int order>
__device__ __forceinline__
double deriv_prefac_t(const double a){
    if constexpr (order == 0){
        return 1.0;
    } else if constexpr (order == 1){
        return -2.0 * a;
    } else if constexpr (order == 2){
        return 4.0 * a * a;
    } else {
        double p = 1.0;
        for (int k = 0; k < order; k++){
            p *= (-2.0 * a);
        }
        return p;
    }
}

__device__ __forceinline__
double deriv_prefac_rt(const double a, const int order){
    if (order == 0){
        return 1.0;
    } else if (order == 1){
        return -2.0 * a;
    } else if (order == 2){
        return 4.0 * a * a;
    }
    double p = 1.0;
    for (int k = 0; k < order; k++){
        p *= (-2.0 * a);
    }
    return p;
}

__device__ __forceinline__
double int_pow_rad(const double r, const int n){
    if (n == 2) return r * r;
    if (n == 1) return r;
    if (n == 0) return 1.0;
    if (n > 2){
        double p = r * r;
        for (int k = 2; k < n; k++){
            p *= r;
        }
        return p;
    }
    double inv_r = 1.0 / r;
    double p = inv_r;
    for (int k = 1; k < -n; k++){
        p *= inv_r;
    }
    return p;
}

// Fast closed-form 0.5 * Gamma(m1 / 2) * gamma^(-m1 / 2) for integer m1 >= 1,
// avoiding heavy IEEE pow() and tgamma() device subroutine calls (and their
// ABI stack frames).
__device__ __forceinline__
double half_gamma_inv_pow(const int m1, const double gamma){
    constexpr double SQRT_PI = 1.7724538509055160273;
    const double inv_g = 1.0 / gamma;
    const int n = m1 >> 1;
    double p_inv = 1.0;
    for (int t = 0; t < n; t++){
        p_inv *= inv_g;
    }
    if ((m1 & 1) == 0){
        return 0.5 * _factorial[n - 1] * p_inv;
    } else {
        return ldexp(SQRT_PI * factorial2(2 * n - 1), -(n + 1)) * p_inv * rsqrt(gamma);
    }
}

__device__ __forceinline__
double rad_part(const int ish, const int *ecpbas, const double *env){
    if (threadIdx.x >= NGAUSS){
        return 0.0;
    }
    const int npk = ecpbas[ish*BAS_SLOTS+NPRIM_OF];
    const int r_order = ecpbas[ish*BAS_SLOTS+RADI_POWER];
    const int exp_ptr = ecpbas[ish*BAS_SLOTS+PTR_EXP];
    const int coeff_ptr = ecpbas[ish*BAS_SLOTS+PTR_COEFF];

    const double r = gc_r[threadIdx.x];
    double u1 = 0.0;
    for (int kp = 0; kp < npk; kp++){
        const double ak = env[exp_ptr+kp];
        const double ck = env[coeff_ptr+kp];
        u1 += ck * exp(-ak * r * r);
    }
    return u1 * int_pow_rad(r, r_order) * gc_w[threadIdx.x];
}

/*
 * One-centre type-2 radial integrals in closed form.
 *
 * When bra shell, ket shell and the ECP sit on the same atom (rca = rcb = 0)
 * every Bessel factor collapses to i_0(0) = 1, so only rad_all[p, 0, 0]
 * survives and it is a sum of plain Gaussian moments:
 *
 *   rad_all[p,0,0] = sum_k c_k sum_ip sum_jp c_ip c_jp (-2a_ip)^oi (-2a_jp)^oj
 *                    * Gamma((m+1)/2) / (2 gamma^((m+1)/2)),
 *   m = p + n_k,  gamma = a_ip + a_jp + a_k .
 *
 * Called directly in place of the 256-point Bessel quadrature whenever
 * oa.onsite is true (after rad_all has been zeroed). Ends with __syncthreads().
 */
struct OnsiteArgs {
    bool onsite;
    int oi, oj;
    int npi, npj;
    const double *ai, *ci, *aj, *cj;
    int ksh;
    const int *ecpbas, *ecploc;
    const double *env;
};

__device__ __forceinline__
OnsiteArgs make_onsite(const double dca, const double dcb, const int oi, const int oj,
                       const int npi, const double *ai, const double *ci,
                       const int npj, const double *aj, const double *cj,
                       const int ksh, const int *ecpbas, const int *ecploc, const double *env)
{
    OnsiteArgs oa;
    oa.onsite = (dca < 1e-12 && dcb < 1e-12);
    oa.oi = oi; oa.oj = oj;
    oa.npi = npi; oa.npj = npj;
    oa.ai = ai; oa.ci = ci; oa.aj = aj; oa.cj = cj;
    oa.ksh = ksh; oa.ecpbas = ecpbas; oa.ecploc = ecploc; oa.env = env;
    return oa;
}

__device__
void type2_rad_all_onsite(double *rad_all, const int LIJ, const int LIC1, const int LJC1,
                          const OnsiteArgs oa)
{
    if (!oa.onsite){
        return;
    }
    for (int p = threadIdx.x; p <= LIJ; p += blockDim.x){
        double s = 0.0;
        for (int ip = 0; ip < oa.npi; ip++){
            const double ai_p = oa.ai[ip];
            const double fi = oa.ci[ip] * deriv_prefac_rt(ai_p, oa.oi);
            for (int jp = 0; jp < oa.npj; jp++){
                const double aj_p = oa.aj[jp];
                const double fij = fi * oa.cj[jp] * deriv_prefac_rt(aj_p, oa.oj);
                const double aij = ai_p + aj_p;
                for (int kbas = oa.ecploc[oa.ksh]; kbas < oa.ecploc[oa.ksh+1]; kbas++){
                    const int npk = oa.ecpbas[kbas*BAS_SLOTS+NPRIM_OF];
                    const int m1 = p + oa.ecpbas[kbas*BAS_SLOTS+RADI_POWER] + 1;
                    const double *ak = oa.env + oa.ecpbas[kbas*BAS_SLOTS+PTR_EXP];
                    const double *ck = oa.env + oa.ecpbas[kbas*BAS_SLOTS+PTR_COEFF];
                    for (int kp = 0; kp < npk; kp++){
                        s += ck[kp] * fij * half_gamma_inv_pow(m1, aij + ak[kp]);
                    }
                }
            }
        }
        rad_all[p*LIC1*LJC1] = s;
    }
    __syncthreads();
}

__device__
void cache_fac(double *fx, int LI, double *ri){
    const int LI1 = LI + 1;
    double xx[AO_LMAX_IP+1], yy[AO_LMAX_IP+1], zz[AO_LMAX_IP+1];
    xx[0] = 1; yy[0] = 1; zz[0] = 1;
    for (int i = 1; i <= LI; i++){
        xx[i] = xx[i-1] * ri[0];
        yy[i] = yy[i-1] * ri[1];
        zz[i] = zz[i-1] * ri[2];
    }

    const int nfi = (LI1+1)*LI1/2;
    for (int i = 0; i <= LI; i++){
        const int xoffset = i*(i+1)/2;
        const int yoffset = xoffset + nfi;
        const int zoffset = yoffset + nfi;
        for (int j = 0; j <= i; j++){
            const double bfac = _binom[xoffset+j]; // binom(i,j)
            fx[xoffset+j] = bfac * xx[i-j];
            fx[yoffset+j] = bfac * yy[i-j];
            fx[zoffset+j] = bfac * zz[i-j];
        }
    }
}

template <int LI> __device__
void cache_fac(double *fx, double *ri){
    constexpr int LI1 = LI + 1;
    double xx[LI1], yy[LI1], zz[LI1];
    xx[0] = 1; yy[0] = 1; zz[0] = 1;
    for (int i = 1; i <= LI; i++){
        xx[i] = xx[i-1] * ri[0];
        yy[i] = yy[i-1] * ri[1];
        zz[i] = zz[i-1] * ri[2];
    }

    constexpr int nfi = (LI1+1)*LI1/2;
    for (int i = 0; i <= LI; i++){
        const int xoffset = i*(i+1)/2;
        const int yoffset = xoffset + nfi;
        const int zoffset = yoffset + nfi;
        for (int j = 0; j <= i; j++){
            const double bfac = _binom[xoffset+j]; // binom(i,j)
            fx[xoffset+j] = bfac * xx[i-j];
            fx[yoffset+j] = bfac * yy[i-j];
            fx[zoffset+j] = bfac * zz[i-j];
        }
    }
}

__device__ __forceinline__
double warp_reduce_sum(double val) {
    __syncwarp();
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__
void block_reduce_NoSync(double val, double *d_out) {
    val = warp_reduce_sum(val);
    if ((threadIdx.x & 31) == 0 && val != 0.0) {
        atomicAdd(d_out, val);
    }
}

__device__ __forceinline__
void block_reduce(double val, double *d_out) {
    block_reduce_NoSync(val, d_out);
    __syncthreads();
}

__device__ __forceinline__
void set_shared_memory(double *smem, const int size) {
    for (int i = threadIdx.x; i < size; i += blockDim.x) {
        smem[i] = 0.0;
    }
    __syncthreads();
}

__device__
void _li_up(double *out, double *buf, const int li, const int lj){
    const int nfj = (lj+1) * (lj+2) / 2;
    const int nfi = (li+1) * (li+2) / 2;
    const int nfi0 = li * (li+1) / 2;
    double *outx = out;
    double *outy = outx + nfi*nfj;
    double *outz = outy + nfi*nfj;
    const double fac = 1.0 / _ecp_fac[li-1];
    for (int ij = threadIdx.x; ij < nfi0*nfj; ij+=blockDim.x){
        const int i = ij % nfi0;
        const int j = ij / nfi0;
        const double yfac = fac * (_cart_pow_y[i] + 1);
        const double zfac = fac * (_cart_pow_z[i] + 1);
        const double xfac = fac * (li-1 - _cart_pow_y[i] - _cart_pow_z[i] + 1);

        atomicAdd(outx + j*nfi +          i, xfac * buf[j*nfi0 + i]);
        atomicAdd(outy + j*nfi + _y_addr[i], yfac * buf[j*nfi0 + i]);
        atomicAdd(outz + j*nfi + _z_addr[i], zfac * buf[j*nfi0 + i]);
    }
}

__device__
void _li_up_and_write(double *out, double *buf, const int li, const int lj, const int nao){
    const int nfi0 = li * (li+1) / 2;
    const int nfj = (lj+1) * (lj+2) / 2;
    double *outxx = out ;
    double *outxy = out + nao*nao;
    double *outxz = out + 2*nao*nao;
    double *outyx = out + 3*nao*nao;
    double *outyy = out + 4*nao*nao;
    double *outyz = out + 5*nao*nao;
    double *outzx = out + 6*nao*nao;
    double *outzy = out + 7*nao*nao;
    double *outzz = out + 8*nao*nao;
    const double fac = 1.0 / _ecp_fac[li-1];
    for (int ij = threadIdx.x; ij < nfi0*nfj; ij+=blockDim.x){
        const int i = ij % nfi0;
        const int j = ij / nfi0;
        const double yfac = fac * (_cart_pow_y[i] + 1);
        const double zfac = fac * (_cart_pow_z[i] + 1);
        const double xfac = fac * (li-1 - _cart_pow_y[i] - _cart_pow_z[i] + 1);

        const int i_addr[3] = {i, _y_addr[i], _z_addr[i]};
        atomicAdd(outxx + j + i_addr[0]*nao, xfac * buf[j*nfi0 + i]);
        atomicAdd(outxy + j + i_addr[1]*nao, yfac * buf[j*nfi0 + i]);
        atomicAdd(outxz + j + i_addr[2]*nao, zfac * buf[j*nfi0 + i]);

        atomicAdd(outyx + j + i_addr[0]*nao, xfac * buf[j*nfi0 + i + nfi0*nfj]);
        atomicAdd(outyy + j + i_addr[1]*nao, yfac * buf[j*nfi0 + i + nfi0*nfj]);
        atomicAdd(outyz + j + i_addr[2]*nao, zfac * buf[j*nfi0 + i + nfi0*nfj]);

        atomicAdd(outzx + j + i_addr[0]*nao, xfac * buf[j*nfi0 + i + 2*nfi0*nfj]);
        atomicAdd(outzy + j + i_addr[1]*nao, yfac * buf[j*nfi0 + i + 2*nfi0*nfj]);
        atomicAdd(outzz + j + i_addr[2]*nao, zfac * buf[j*nfi0 + i + 2*nfi0*nfj]);
    }
}


__device__
void _li_down(double *out, double *buf, const int li, const int lj){
    const int nfi = (li+1) * (li+2) / 2;
    const int nfj = (lj+1) * (lj+2) / 2;
    const int nfi1= (li+2) * (li+3) / 2;
    double *outx = out;
    double *outy = outx + nfi*nfj;
    double *outz = outy + nfi*nfj;
    const double fac = _ecp_fac[li];

    for (int ij = threadIdx.x; ij < nfi*nfj; ij+=blockDim.x){
        const int i = ij % nfi;
        const int j = ij / nfi;
        atomicAdd(outx + j*nfi+i, fac * buf[j*nfi1+i]);
        atomicAdd(outy + j*nfi+i, fac * buf[j*nfi1+_y_addr[i]]);
        atomicAdd(outz + j*nfi+i, fac * buf[j*nfi1+_z_addr[i]]);
    }
}

__device__
void _li_down_and_write(double *out, double *buf, const int li, const int lj, const int nao){
    const int nfi = (li+1) * (li+2) / 2;
    const int nfj = (lj+1) * (lj+2) / 2;
    const int nfi1= (li+2) * (li+3) / 2;
    double *outxx = out ;
    double *outxy = out + nao*nao;
    double *outxz = out + 2*nao*nao;
    double *outyx = out + 3*nao*nao;
    double *outyy = out + 4*nao*nao;
    double *outyz = out + 5*nao*nao;
    double *outzx = out + 6*nao*nao;
    double *outzy = out + 7*nao*nao;
    double *outzz = out + 8*nao*nao;
    const double fac = _ecp_fac[li];

    for (int ij = threadIdx.x; ij < nfi*nfj; ij+=blockDim.x){
        const int i = ij % nfi;
        const int j = ij / nfi;
        const int i_addr[3] = {i, _y_addr[i], _z_addr[i]};

        atomicAdd(outxx + j + i*nao, fac * buf[j*nfi1 + i_addr[0]]);
        atomicAdd(outxy + j + i*nao, fac * buf[j*nfi1 + i_addr[1]]);
        atomicAdd(outxz + j + i*nao, fac * buf[j*nfi1 + i_addr[2]]);

        atomicAdd(outyx + j + i*nao, fac * buf[j*nfi1 + i_addr[0] + nfi1*nfj]);
        atomicAdd(outyy + j + i*nao, fac * buf[j*nfi1 + i_addr[1] + nfi1*nfj]);
        atomicAdd(outyz + j + i*nao, fac * buf[j*nfi1 + i_addr[2] + nfi1*nfj]);

        atomicAdd(outzx + j + i*nao, fac * buf[j*nfi1 + i_addr[0] + 2*nfi1*nfj]);
        atomicAdd(outzy + j + i*nao, fac * buf[j*nfi1 + i_addr[1] + 2*nfi1*nfj]);
        atomicAdd(outzz + j + i*nao, fac * buf[j*nfi1 + i_addr[2] + 2*nfi1*nfj]);
    }
}


__device__
void _lj_up_and_write(double *out, double *buf, const int li, const int lj, const int nao){
    const int nfi = (li+1)*(li+2)/2;
    const int nfj0 = lj * (lj+1) / 2;
    double *outxx = out;
    double *outxy = out + nao*nao;
    double *outxz = out + 2*nao*nao;
    double *outyx = out + 3*nao*nao;
    double *outyy = out + 4*nao*nao;
    double *outyz = out + 5*nao*nao;
    double *outzx = out + 6*nao*nao;
    double *outzy = out + 7*nao*nao;
    double *outzz = out + 8*nao*nao;
    const double fac = 1.0 / _ecp_fac[lj-1];
    for (int ij = threadIdx.x; ij < nfi*nfj0; ij+=blockDim.x){
        const int i = ij % nfi;
        const int j = ij / nfi;
        const double yfac = fac * (_cart_pow_y[j] + 1);
        const double zfac = fac * (_cart_pow_z[j] + 1);
        const double xfac = fac * (lj-1 - _cart_pow_y[j] - _cart_pow_z[j] + 1);
        const int j_addr[3] = {j, _y_addr[j], _z_addr[j]};

        atomicAdd(outxx + j_addr[0] + nao*i, xfac * buf[j*nfi + i]);
        atomicAdd(outxy + j_addr[1] + nao*i, yfac * buf[j*nfi + i]);
        atomicAdd(outxz + j_addr[2] + nao*i, zfac * buf[j*nfi + i]);

        atomicAdd(outyx + j_addr[0] + nao*i, xfac * buf[j*nfi + i + nfi*nfj0]);
        atomicAdd(outyy + j_addr[1] + nao*i, yfac * buf[j*nfi + i + nfi*nfj0]);
        atomicAdd(outyz + j_addr[2] + nao*i, zfac * buf[j*nfi + i + nfi*nfj0]);

        atomicAdd(outzx + j_addr[0] + nao*i, xfac * buf[j*nfi + i + 2*nfi*nfj0]);
        atomicAdd(outzy + j_addr[1] + nao*i, yfac * buf[j*nfi + i + 2*nfi*nfj0]);
        atomicAdd(outzz + j_addr[2] + nao*i, zfac * buf[j*nfi + i + 2*nfi*nfj0]);
    }
}

__device__
void _lj_down_and_write(double *out, double *buf, const int li, const int lj, const int nao){
    const int nfi = (li+1) * (li+2) / 2;
    const int nfj = (lj+1) * (lj+2) / 2;
    const int nfj1 = (lj+2) * (lj+3) / 2;
    double *outxx = out ;
    double *outxy = out + nao*nao;
    double *outxz = out + 2*nao*nao;
    double *outyx = out + 3*nao*nao;
    double *outyy = out + 4*nao*nao;
    double *outyz = out + 5*nao*nao;
    double *outzx = out + 6*nao*nao;
    double *outzy = out + 7*nao*nao;
    double *outzz = out + 8*nao*nao;
    const double fac = _ecp_fac[lj];
    for (int ij = threadIdx.x; ij < nfi*nfj; ij+=blockDim.x){
        const int i = ij % nfi;
        const int j = ij / nfi;
        const int j_addr[3] = {j, _y_addr[j], _z_addr[j]};

        atomicAdd(outxx + j + i*nao, fac * buf[j_addr[0]*nfi + i]);
        atomicAdd(outxy + j + i*nao, fac * buf[j_addr[1]*nfi + i]);
        atomicAdd(outxz + j + i*nao, fac * buf[j_addr[2]*nfi + i]);

        atomicAdd(outyx + j + i*nao, fac * buf[j_addr[0]*nfi + i + nfi*nfj1]);
        atomicAdd(outyy + j + i*nao, fac * buf[j_addr[1]*nfi + i + nfi*nfj1]);
        atomicAdd(outyz + j + i*nao, fac * buf[j_addr[2]*nfi + i + nfi*nfj1]);

        atomicAdd(outzx + j + i*nao, fac * buf[j_addr[0]*nfi + i + 2*nfi*nfj1]);
        atomicAdd(outzy + j + i*nao, fac * buf[j_addr[1]*nfi + i + 2*nfi*nfj1]);
        atomicAdd(outzz + j + i*nao, fac * buf[j_addr[2]*nfi + i + 2*nfi*nfj1]);
    }
}

/*
__device__
void _li_up_up(double *out, double *buf, const int li, const int lj){
    const int nfi = (li+1) * (li+2) / 2;
    const int nfj = (lj+1) * (lj+2) / 2;
    const int nfi0 = (li-1) * li / 2;
    double *outxx = out;
    double *outxy = out + nfi*nfj;
    double *outxz = out + 2*nfi*nfj;
    double *outyx = out + 3*nfi*nfj;
    double *outyy = out + 4*nfi*nfj;
    double *outyz = out + 5*nfi*nfj;
    double *outzx = out + 6*nfi*nfj;
    double *outzy = out + 7*nfi*nfj;
    double *outzz = out + 8*nfi*nfj;
    const double fac = 1.0 / _ecp_fac[li-1] / _ecp_fac[lj-2];
    for (int ij = threadIdx.x; ij < nfi0*nfj; ij+=blockDim.x){
        const int i = ij % nfi0;
        const int j = ij / nfi0;
        const double ypow1 = _cart_pow_y[i] + 1;
        const double zpow1 = _cart_pow_z[i] + 1;
        const double xpow1 = li-1 - _cart_pow_y[i] - _cart_pow_z[i] + 1;

        const double ypow2 = _cart_pow_y[i] + 2;
        const double zpow2 = _cart_pow_z[i] + 2;
        const double xpow2 = li-1 - _cart_pow_y[i] - _cart_pow_z[i] + 2;

        const int idx = i;
        const int idy = _y_addr[i];
        const int idz = _z_addr[i];

        outxx[j*nfi +          idx] += fac * xpow1 * xpow2 * buf[j*nfi0 + i];
        outxy[j*nfi + _y_addr[idx]] += fac * xpow2 * ypow2 * buf[j*nfi0 + i];
        outxz[j*nfi + _z_addr[idx]] += fac * xpow2 * zpow2 * buf[j*nfi0 + i];

        outyx[j*nfi +          idy] += fac * xpow2 * ypow2 * buf[j*nfi0 + i];
        outyy[j*nfi + _y_addr[idy]] += fac * ypow1 * ypow2 * buf[j*nfi0 + i];
        outyz[j*nfi + _z_addr[idy]] += fac * ypow2 * zpow2 * buf[j*nfi0 + i];

        outzx[j*nfi +          idz] += fac * xpow2 * zpow2 * buf[j*nfi0 + i];
        outzy[j*nfi + _y_addr[idz]] += fac * ypow2 * zpow2 * buf[j*nfi0 + i];
        outzz[j*nfi + _z_addr[idz]] += fac * zpow1 * zpow2 * buf[j*nfi0 + i];
    }
    __syncthreads();
}

__device__
void _li_up_down(double *out, double *buf, const int li, const int lj){
    const int nfi = (li+1) * (li+2) / 2;
    const int nfj = (lj+1) * (lj+2) / 2;
    double *outxx = out;
    double *outxy = out + nfi*nfj;
    double *outxz = out + 2*nfi*nfj;
    double *outyx = out + 3*nfi*nfj;
    double *outyy = out + 4*nfi*nfj;
    double *outyz = out + 5*nfi*nfj;
    double *outzx = out + 6*nfi*nfj;
    double *outzy = out + 7*nfi*nfj;
    double *outzz = out + 8*nfi*nfj;

    for (int ij = threadIdx.x; ij < nfi*nfj; ij+=blockDim.x){
        const int i = ij % nfi;
        const int j = ij / nfi;
        const double yfac = _cart_pow_y[i];
        const double zfac = _cart_pow_z[i];
        const double xfac = li-1 - _cart_pow_y[i] - _cart_pow_z[i];

        outxx[j*nfi +          i] += xfac * buf[j*nfi + i];
        outxy[j*nfi + _y_addr[i]] += yfac * buf[j*nfi + i];
        outxz[j*nfi + _z_addr[i]] += zfac * buf[j*nfi + i];

        outyx[j*nfi +          i] += xfac * buf[j*nfi + _y_addr[i]];
        outyy[j*nfi + _y_addr[i]] += yfac * buf[j*nfi + _y_addr[i]];
        outyz[j*nfi + _z_addr[i]] += zfac * buf[j*nfi + _y_addr[i]];

        outzx[j*nfi +          i] += xfac * buf[j*nfi + _z_addr[i]];
        outzy[j*nfi + _y_addr[i]] += yfac * buf[j*nfi + _z_addr[i]];
        outzz[j*nfi + _z_addr[i]] += zfac * buf[j*nfi + _z_addr[i]];
    }
    __syncthreads();
}

__device__
void _li_down_down(double *out, double *buf, const int li, const int lj){
    const int nfi = (li+1) * (li+2) / 2;
    const int nfj = (lj+1) * (lj+2) / 2;
    const int nfi2 = (li+3) * (li+4) / 2;
    double *outxx = out;
    double *outxy = out + nfi*nfj;
    double *outxz = out + 2*nfi*nfj;
    double *outyx = out + 3*nfi*nfj;
    double *outyy = out + 4*nfi*nfj;
    double *outyz = out + 5*nfi*nfj;
    double *outzx = out + 6*nfi*nfj;
    double *outzy = out + 7*nfi*nfj;
    double *outzz = out + 8*nfi*nfj;
    const double fac = _ecp_fac[li] / _ecp_fac[li+2];
    for (int ij = threadIdx.x; ij < nfi*nfj; ij+=blockDim.x){
        const int i = ij % nfi;
        const int j = ij / nfi;

        const int idx = i;
        const int idy = _y_addr[i];
        const int idz = _z_addr[i];

        outxx[j*nfi + i] += fac * buf[j*nfi2 + idx];
        outxy[j*nfi + i] += fac * buf[j*nfi2 + idy];
        outxz[j*nfi + i] += fac * buf[j*nfi2 + idz];

        outyx[j*nfi + i] += fac * buf[j*nfi2 + _y_addr[idx]];
        outyy[j*nfi + i] += fac * buf[j*nfi2 + _y_addr[idy]];
        outyz[j*nfi + i] += fac * buf[j*nfi2 + _y_addr[idz]];

        outzx[j*nfi + i] += fac * buf[j*nfi2 + _z_addr[idx]];
        outzy[j*nfi + i] += fac * buf[j*nfi2 + _z_addr[idy]];
        outzz[j*nfi + i] += fac * buf[j*nfi2 + _z_addr[idz]];
    }
    __syncthreads();
}
*/