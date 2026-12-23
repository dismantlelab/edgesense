// Portable single-text inference. Build with -O3 -std=c++17 -fPIC -shared.
// The input arrays are borrowed for the duration of the call. No heap allocations.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <algorithm>

namespace {
constexpr int D=128, vocab=24576;

template<int groups, int bits>
int pool(const int32_t* ids, size_t n, const uint8_t* rows,
         const float* scales, const int8_t* gate, float gain, float* out) {
    constexpr int stride = D*bits/8;
    constexpr int lanes = D/groups;
    std::fill(out, out+D, 0.0f);
    for (size_t i=0; i<n; ++i) {
        const int id = ids[i];
        if (!id) continue;
        const uint8_t* p = rows + size_t(id)*stride;
        // Gate rows are stored in the order [left, right]. Gate 0 is zero.
        const int8_t* prev = gate + (i ? ids[i-1] : 0)*2*groups + groups;
        const int8_t* next = gate + (i+1<n ? ids[i+1] : 0)*2*groups;
        for (int g=0; g<groups; ++g) {
            const float a = scales[id]*(1.0f + gain*(prev[g] + next[g]));
            const int start=g*lanes;
            if constexpr (bits==8) {
                const int8_t* v=reinterpret_cast<const int8_t*>(p);
                for (int j=start; j<start+lanes; ++j) out[j]+=a*float(v[j]);
            } else {
                // Each byte holds lanes j and j+8 of a 16-channel block.
                for (int b=start; b<start+lanes; b+=16) {
                    for (int j=0;j<8;++j) {
                        unsigned q=p[b/2+j];
                        out[b+j]+=a*float(int(q & 15)-7);
                        out[b+j+8]+=a*float(int(q >> 4)-7);
                    }
                }
            }
        }
    }
    float ss=0;
    for(int j=0;j<D;++j) ss+=out[j]*out[j];
    if (!(ss>1e-16f) || !std::isfinite(ss)) return -3;
    const float inv=1.0f/std::sqrt(ss);
    for(int j=0;j<D;++j) out[j]*=inv;
    return 0;
}
}

extern "C" int encode128(const int32_t* ids, size_t n, const uint8_t* rows,
    const float* scales, const int8_t* gate, float gain, int groups, int bits, float* out) {
    if (!ids || !rows || !scales || !gate || !out || !n) return -1;
    for(size_t i=0;i<n;++i) if(uint32_t(ids[i])>=vocab) return -2;
    if(groups==1 && bits==8) return pool<1,8>(ids,n,rows,scales,gate,gain,out);
    if(groups==8 && bits==8) return pool<8,8>(ids,n,rows,scales,gate,gain,out);
    if(groups==1 && bits==4) return pool<1,4>(ids,n,rows,scales,gate,gain,out);
    if(groups==8 && bits==4) return pool<8,4>(ids,n,rows,scales,gate,gain,out);
    return -4;
}
