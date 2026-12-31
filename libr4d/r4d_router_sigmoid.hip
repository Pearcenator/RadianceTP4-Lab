/* r4d_router_sigmoid.hip -- RDNA4 (gfx1201) sigmoid correction-bias MoE routing, fused
 * single-workgroup counting sort, and fused BF16 router GEMM + sigmoid top-k + scatter
 * (router_sigmoid_topk_f32, router_sigmoid_topk_scatter_f32,
 * router_sigmoid_gemm_topk_scatter_bf16).
 *
 * Combines zero-LDS L1-cached float4 RouterRankTree selection (SGPR-returning DPP wave reductions,
 * O(1) ballot tie-breaking) for high-occupancy prefill and multi-row scatter with threshold-
 * filtered bitonic top-k and parallel 2-barrier M=1 scatter for low-latency decode GEMV. */
#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_moe_sort.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>

namespace {

using r4d_moesort::Protect;
using r4d_moesort::kMaxExpert;
using r4d_moesort::kScatterSmall;
using r4d_moesort::protect_of;
using r4d_moesort::sort_place;
using r4d_moesort::wave_incl_scan_i32;

__device__ __forceinline__ float r4d_fast_sigmoid(float x) {
    const float e = __builtin_amdgcn_exp2f(x * -1.4426950408889634074f);
    const float d = 1.0f + e;
    const float r = __builtin_amdgcn_rcpf(d);
    return r == 0.0f ? 0.0f : r * __builtin_fmaf(-d, r, 2.0f);
}

__device__ __forceinline__ float ds_exp_ref(float x) { return (float)exp((double)x); }
__device__ __forceinline__ float ds_log1p_ref(float x) { return (float)log1p((double)x); }

/* The same two values without FP64 on the common path (gfx1201's FP64 rate makes a wave's double
 * exp + log1p cost microseconds, so the router's sqrt(softplus) over 12 experts a lane spent most of
 * its time in FP64). Each is formed
 * in float-float (|error| ~2^-46 for exp, ~2^-40 for log1p, relative), and kept only when every
 * real within a bound of that (2^-43, 2^-38: the double routine's own error is far below) rounds
 * to the same float; otherwise (about one input in 2^17 / 2^13, and outside the reduced ranges)
 * the lane runs the double routine itself. So the float returned is the double routine's, bit for
 * bit, for every input: checked exhaustively on gfx1201 over all 2^32 floats against
 * ds_exp_ref / ds_log1p_ref. Tables: 2^(j/64) as hi + lo;
 * R_j = RN(1/(1 + j/256)) and -log(R_j) as hi + lo. */
__device__ __constant__ uint32_t kDsExpHi[64] = {
    0x3f800000u, 0x3f8164d2u, 0x3f82cd87u, 0x3f843a29u, 0x3f85aac3u, 0x3f871f62u, 0x3f88980fu, 0x3f8a14d5u,
    0x3f8b95c2u, 0x3f8d1adfu, 0x3f8ea43au, 0x3f9031dcu, 0x3f91c3d3u, 0x3f935a2bu, 0x3f94f4f0u, 0x3f96942du,
    0x3f9837f0u, 0x3f99e046u, 0x3f9b8d3au, 0x3f9d3edau, 0x3f9ef532u, 0x3fa0b051u, 0x3fa27043u, 0x3fa43516u,
    0x3fa5fed7u, 0x3fa7cd94u, 0x3fa9a15bu, 0x3fab7a3au, 0x3fad583fu, 0x3faf3b79u, 0x3fb123f6u, 0x3fb311c4u,
    0x3fb504f3u, 0x3fb6fd92u, 0x3fb8fbafu, 0x3fbaff5bu, 0x3fbd08a4u, 0x3fbf179au, 0x3fc12c4du, 0x3fc346cdu,
    0x3fc5672au, 0x3fc78d75u, 0x3fc9b9beu, 0x3fcbec15u, 0x3fce248cu, 0x3fd06334u, 0x3fd2a81eu, 0x3fd4f35bu,
    0x3fd744fdu, 0x3fd99d16u, 0x3fdbfbb8u, 0x3fde60f5u, 0x3fe0ccdfu, 0x3fe33f89u, 0x3fe5b907u, 0x3fe8396au,
    0x3feac0c7u, 0x3fed4f30u, 0x3fefe4bau, 0x3ff28177u, 0x3ff5257du, 0x3ff7d0dfu, 0x3ffa83b3u, 0x3ffd3e0cu,
};
__device__ __constant__ uint32_t kDsExpLo[64] = {
    0x00000000u, 0xb1c43fd0u, 0xb34ea7a9u, 0xb2f14c87u, 0x334f9891u, 0xb352c2e6u, 0xb37eda4bu, 0x336a92deu,
    0xb260aba1u, 0x3336fcb7u, 0xb3697465u, 0x330628cdu, 0x33675624u, 0x32bc4f9cu, 0xb32e0212u, 0x32dc8061u,
    0x33231b71u, 0xb359be90u, 0xb30c5563u, 0xb331a601u, 0x33412342u, 0x31fb9715u, 0x30c3125au, 0xb323ec33u,
    0xb32c9d5eu, 0xb3162d36u, 0xb3162b08u, 0xb314ad82u, 0xb22deaf6u, 0xb3252debu, 0xb37c5aa8u, 0x32154889u,
    0x32cfe77au, 0xb266b974u, 0x330ec5f7u, 0xb31bd983u, 0xb3414fe8u, 0xb3130b1au, 0xb2d6663eu, 0xb2976da2u,
    0x320aa837u, 0xb2dd5119u, 0xb37323a2u, 0xb006c6c2u, 0x3228fc24u, 0xb2944353u, 0xb35c1daau, 0xb3286024u,
    0xb2d4a58au, 0xb2f61d41u, 0xb3504a1cu, 0xb37b43e3u, 0xb21eab59u, 0x33657d15u, 0xb2441be6u, 0x33207898u,
    0xb24116deu, 0x3276cca1u, 0xb348464au, 0x32f167ffu, 0x32292436u, 0x336615a2u, 0xb2923758u, 0x31cf486cu,
};
__device__ __constant__ uint32_t kDsLogR[256] = {
    0x3f800000u, 0x3f7f00ffu, 0x3f7e03f8u, 0x3f7d08e5u, 0x3f7c0fc1u, 0x3f7b1885u, 0x3f7a232du, 0x3f792fb2u,
    0x3f783e10u, 0x3f774e40u, 0x3f76603eu, 0x3f757404u, 0x3f74898du, 0x3f73a0d5u, 0x3f72b9d6u, 0x3f71d48cu,
    0x3f70f0f1u, 0x3f700f01u, 0x3f6f2eb7u, 0x3f6e500fu, 0x3f6d7304u, 0x3f6c9791u, 0x3f6bbdb3u, 0x3f6ae564u,
    0x3f6a0ea1u, 0x3f693965u, 0x3f6865acu, 0x3f679373u, 0x3f66c2b4u, 0x3f65f36du, 0x3f652598u, 0x3f645933u,
    0x3f638e39u, 0x3f62c4a7u, 0x3f61fc78u, 0x3f6135aau, 0x3f607038u, 0x3f5fac1fu, 0x3f5ee95cu, 0x3f5e27ebu,
    0x3f5d67c9u, 0x3f5ca8f1u, 0x3f5beb62u, 0x3f5b2f17u, 0x3f5a740eu, 0x3f59ba42u, 0x3f5901b2u, 0x3f584a5au,
    0x3f579436u, 0x3f56df44u, 0x3f562b81u, 0x3f5578e9u, 0x3f54c77bu, 0x3f541733u, 0x3f53680du, 0x3f52ba08u,
    0x3f520d21u, 0x3f516154u, 0x3f50b6a0u, 0x3f500d01u, 0x3f4f6475u, 0x3f4ebcf9u, 0x3f4e168au, 0x3f4d7127u,
    0x3f4ccccdu, 0x3f4c2978u, 0x3f4b8728u, 0x3f4ae5d8u, 0x3f4a4588u, 0x3f49a634u, 0x3f4907dau, 0x3f486a79u,
    0x3f47ce0cu, 0x3f473294u, 0x3f46980cu, 0x3f45fe74u, 0x3f4565c8u, 0x3f44ce08u, 0x3f443730u, 0x3f43a13eu,
    0x3f430c31u, 0x3f427806u, 0x3f41e4bcu, 0x3f415250u, 0x3f40c0c1u, 0x3f40300cu, 0x3f3fa030u, 0x3f3f112bu,
    0x3f3e82fau, 0x3f3df59du, 0x3f3d6910u, 0x3f3cdd53u, 0x3f3c5264u, 0x3f3bc841u, 0x3f3b3ee7u, 0x3f3ab656u,
    0x3f3a2e8cu, 0x3f39a786u, 0x3f392144u, 0x3f389bc3u, 0x3f381703u, 0x3f379301u, 0x3f370fbbu, 0x3f368d31u,
    0x3f360b61u, 0x3f358a48u, 0x3f3509e7u, 0x3f348a3au, 0x3f340b41u, 0x3f338cfau, 0x3f330f63u, 0x3f32927cu,
    0x3f321643u, 0x3f319ab6u, 0x3f311fd4u, 0x3f30a59bu, 0x3f302c0bu, 0x3f2fb322u, 0x3f2f3adeu, 0x3f2ec33eu,
    0x3f2e4c41u, 0x3f2dd5e6u, 0x3f2d602bu, 0x3f2ceb10u, 0x3f2c7692u, 0x3f2c02b0u, 0x3f2b8f6au, 0x3f2b1cbeu,
    0x3f2aaaabu, 0x3f2a392fu, 0x3f29c84au, 0x3f2957fbu, 0x3f28e83fu, 0x3f287917u, 0x3f280a81u, 0x3f279c7bu,
    0x3f272f05u, 0x3f26c21eu, 0x3f2655c4u, 0x3f25e9f7u, 0x3f257eb5u, 0x3f2513fdu, 0x3f24a9cfu, 0x3f244029u,
    0x3f23d70au, 0x3f236e72u, 0x3f23065eu, 0x3f229ecfu, 0x3f2237c3u, 0x3f21d13au, 0x3f216b31u, 0x3f2105a9u,
    0x3f20a0a1u, 0x3f203c17u, 0x3f1fd80au, 0x3f1f747au, 0x3f1f1166u, 0x3f1eaecdu, 0x3f1e4cadu, 0x3f1deb07u,
    0x3f1d89d9u, 0x3f1d2922u, 0x3f1cc8e1u, 0x3f1c6917u, 0x3f1c09c1u, 0x3f1baadfu, 0x3f1b4c70u, 0x3f1aee73u,
    0x3f1a90e8u, 0x3f1a33cdu, 0x3f19d723u, 0x3f197ae7u, 0x3f191f1au, 0x3f18c3bbu, 0x3f1868c8u, 0x3f180e41u,
    0x3f17b426u, 0x3f175a75u, 0x3f17012eu, 0x3f16a850u, 0x3f164fdau, 0x3f15f7ccu, 0x3f15a025u, 0x3f1548e5u,
    0x3f14f209u, 0x3f149b93u, 0x3f144581u, 0x3f13efd2u, 0x3f139a86u, 0x3f13459cu, 0x3f12f114u, 0x3f129cecu,
    0x3f124925u, 0x3f11f5bdu, 0x3f11a2b4u, 0x3f115009u, 0x3f10fdbcu, 0x3f10abccu, 0x3f105a38u, 0x3f100901u,
    0x3f0fb824u, 0x3f0f67a2u, 0x3f0f177au, 0x3f0ec7abu, 0x3f0e7835u, 0x3f0e2918u, 0x3f0dda52u, 0x3f0d8be3u,
    0x3f0d3dcbu, 0x3f0cf009u, 0x3f0ca29cu, 0x3f0c5584u, 0x3f0c08c1u, 0x3f0bbc51u, 0x3f0b7034u, 0x3f0b246bu,
    0x3f0ad8f3u, 0x3f0a8dcdu, 0x3f0a42f8u, 0x3f09f874u, 0x3f09ae41u, 0x3f09645cu, 0x3f091ac7u, 0x3f08d181u,
    0x3f088889u, 0x3f083fdeu, 0x3f07f781u, 0x3f07af70u, 0x3f0767abu, 0x3f072033u, 0x3f06d905u, 0x3f069223u,
    0x3f064b8au, 0x3f06053cu, 0x3f05bf37u, 0x3f05797cu, 0x3f053408u, 0x3f04eeddu, 0x3f04a9fau, 0x3f04655eu,
    0x3f042108u, 0x3f03dcf9u, 0x3f039930u, 0x3f0355adu, 0x3f03126fu, 0x3f02cf75u, 0x3f028cc0u, 0x3f024a4eu,
    0x3f020821u, 0x3f01c636u, 0x3f01848eu, 0x3f014328u, 0x3f010204u, 0x3f00c122u, 0x3f008081u, 0x3f004020u,
};
__device__ __constant__ uint32_t kDsLogHi[256] = {
    0x00000000u, 0x3b7f8056u, 0x3bff015bu, 0x3c3ee24fu, 0x3c7e0545u, 0x3c9e752fu, 0x3cbdc8d6u, 0x3cdcfe05u,
    0x3cfc14c8u, 0x3d0d86c8u, 0x3d1cf437u, 0x3d2c52dbu, 0x3d3ba2ceu, 0x3d4ae41bu, 0x3d5a16f0u, 0x3d693b59u,
    0x3d785185u, 0x3d83acc1u, 0x3d8b29b9u, 0x3d929fb1u, 0x3d9a0ebau, 0x3da176e7u, 0x3da8d837u, 0x3db032c5u,
    0x3db78694u, 0x3dbed3b5u, 0x3dc61a33u, 0x3dcd5a11u, 0x3dd4936cu, 0x3ddbc63fu, 0x3de2f2a6u, 0x3dea189du,
    0x3df1383au, 0x3df85182u, 0x3dff648au, 0x3e0338a8u, 0x3e06bbf4u, 0x3e0a3c2eu, 0x3e0db958u, 0x3e11337au,
    0x3e14aa96u, 0x3e181ebau, 0x3e1b8fe1u, 0x3e1efe16u, 0x3e22695au, 0x3e25d1b9u, 0x3e29372fu, 0x3e2c99c5u,
    0x3e2ff983u, 0x3e33566au, 0x3e36b07eu, 0x3e3a07cau, 0x3e3d5c48u, 0x3e40ae03u, 0x3e43fd04u, 0x3e474948u,
    0x3e4a92d4u, 0x3e4dd9b3u, 0x3e511de0u, 0x3e545f67u, 0x3e579e49u, 0x3e5ada8cu, 0x3e5e1436u, 0x3e614b44u,
    0x3e647fbdu, 0x3e67b1adu, 0x3e6ae10au, 0x3e6e0de7u, 0x3e71383bu, 0x3e746013u, 0x3e778570u, 0x3e7aa850u,
    0x3e7dc8c6u, 0x3e807362u, 0x3e82012eu, 0x3e838dc3u, 0x3e851928u, 0x3e86a35au, 0x3e882c5fu, 0x3e89b438u,
    0x3e8b3ae5u, 0x3e8cc06au, 0x3e8e44c6u, 0x3e8fc7fdu, 0x3e914a0fu, 0x3e92cb01u, 0x3e944ad0u, 0x3e95c981u,
    0x3e974716u, 0x3e98c38du, 0x3e9a3eeeu, 0x3e9bb934u, 0x3e9d3263u, 0x3e9eaa7cu, 0x3ea02185u, 0x3ea19779u,
    0x3ea30c5du, 0x3ea48034u, 0x3ea5f2fdu, 0x3ea764bbu, 0x3ea8d56cu, 0x3eaa4515u, 0x3eabb3bau, 0x3ead2156u,
    0x3eae8dedu, 0x3eaff984u, 0x3eb16416u, 0x3eb2cdabu, 0x3eb43640u, 0x3eb59dd8u, 0x3eb70476u, 0x3eb86a18u,
    0x3eb9cebfu, 0x3ebb3270u, 0x3ebc952au, 0x3ebdf6f1u, 0x3ebf57c2u, 0x3ec0b7a0u, 0x3ec2168eu, 0x3ec3748du,
    0x3ec4d19du, 0x3ec62dbfu, 0x3ec788f5u, 0x3ec8e33eu, 0x3eca3c9fu, 0x3ecb951au, 0x3eccecacu, 0x3ece4358u,
    0x3ecf991eu, 0x3ed0ee04u, 0x3ed24205u, 0x3ed39524u, 0x3ed4e766u, 0x3ed638c6u, 0x3ed78949u, 0x3ed8d8f1u,
    0x3eda27bdu, 0x3edb75adu, 0x3edcc2c5u, 0x3ede0f04u, 0x3edf5a6du, 0x3ee0a501u, 0x3ee1eebeu, 0x3ee337a7u,
    0x3ee47fbfu, 0x3ee5c702u, 0x3ee70d79u, 0x3ee8531eu, 0x3ee997f4u, 0x3eeadbfbu, 0x3eec1f3au, 0x3eed61abu,
    0x3eeea34fu, 0x3eefe42bu, 0x3ef12441u, 0x3ef2638eu, 0x3ef3a213u, 0x3ef4dfd2u, 0x3ef61ccfu, 0x3ef75906u,
    0x3ef8947au, 0x3ef9cf2du, 0x3efb0921u, 0x3efc4250u, 0x3efd7ac3u, 0x3efeb278u, 0x3effe96fu, 0x3f008fd6u,
    0x3f012a95u, 0x3f01c4f8u, 0x3f025efdu, 0x3f02f8a7u, 0x3f0391f3u, 0x3f042ae4u, 0x3f04c37bu, 0x3f055bb7u,
    0x3f05f397u, 0x3f068b1fu, 0x3f07224cu, 0x3f07b921u, 0x3f084f9eu, 0x3f08e5c2u, 0x3f097b8du, 0x3f0a1100u,
    0x3f0aa61fu, 0x3f0b3ae5u, 0x3f0bcf55u, 0x3f0c6370u, 0x3f0cf735u, 0x3f0d8aa5u, 0x3f0e1dc0u, 0x3f0eb088u,
    0x3f0f42fau, 0x3f0fd51au, 0x3f1066e6u, 0x3f10f860u, 0x3f118987u, 0x3f121a5bu, 0x3f12aadfu, 0x3f133b0fu,
    0x3f13caf0u, 0x3f145a80u, 0x3f14e9c0u, 0x3f1578b0u, 0x3f160750u, 0x3f1695a0u, 0x3f1723a2u, 0x3f17b155u,
    0x3f183ebau, 0x3f18cbd0u, 0x3f19589au, 0x3f19e516u, 0x3f1a7144u, 0x3f1afd27u, 0x3f1b88beu, 0x3f1c1407u,
    0x3f1c9f07u, 0x3f1d29bau, 0x3f1db423u, 0x3f1e3e41u, 0x3f1ec812u, 0x3f1f519du, 0x3f1fdaddu, 0x3f2063d2u,
    0x3f20ec7eu, 0x3f2174e3u, 0x3f21fcfeu, 0x3f2284d2u, 0x3f230c5fu, 0x3f2393a1u, 0x3f241a9fu, 0x3f24a154u,
    0x3f2527c4u, 0x3f25adecu, 0x3f2633ceu, 0x3f26b969u, 0x3f273ec1u, 0x3f27c3d2u, 0x3f28489eu, 0x3f28cd25u,
    0x3f29516au, 0x3f29d569u, 0x3f2a5924u, 0x3f2adc9au, 0x3f2b5fceu, 0x3f2be2c0u, 0x3f2c656du, 0x3f2ce7dau,
    0x3f2d6a01u, 0x3f2debe9u, 0x3f2e6d8eu, 0x3f2eeef3u, 0x3f2f7015u, 0x3f2ff0f6u, 0x3f307197u, 0x3f30f1f8u,
};
__device__ __constant__ uint32_t kDsLogLo[256] = {
    0x00000000u, 0x2dac42f0u, 0x2f310679u, 0x2f70215cu, 0xaff03fc2u, 0xae395a38u, 0x307d5b12u, 0x307af91au,
    0x30678338u, 0x30923d99u, 0x2f7f5ec7u, 0xb08371b2u, 0xaf66916eu, 0x30cc8e3fu, 0x3091971du, 0x2fb6c2d7u,
    0x2d0b153bu, 0x30931c8eu, 0xb175c852u, 0xb15f5ebeu, 0x30c37a3cu, 0xb0cb3722u, 0xb03e79ebu, 0x3153750cu,
    0xb151a94bu, 0xb1784ed3u, 0xafe7325du, 0x30a40676u, 0x3124ad57u, 0xb154f125u, 0xaf2438b8u, 0x3116cb36u,
    0x3162af2eu, 0xb0ddd3a7u, 0x2fedf55eu, 0xb1c35a69u, 0x31cd08e6u, 0x315ce858u, 0x3017b3d4u, 0xb1d75a53u,
    0x3103fea6u, 0x31c647feu, 0xb19e1709u, 0x309b318bu, 0xb166905bu, 0x31534abeu, 0x31343687u, 0xb1967df7u,
    0x2fa793d5u, 0x2f655aa2u, 0x31e19d22u, 0xaeff2116u, 0x31021b21u, 0xb1479500u, 0x31441923u, 0x30a21b51u,
    0x2ff456b8u, 0xb1b82047u, 0xae6a54c7u, 0xaff7d0e4u, 0xb16fe800u, 0xb1bf04a5u, 0xb069398au, 0x3190c18du,
    0x31735345u, 0xb1df63a1u, 0x30d3eee6u, 0xb0d504ddu, 0xb06a868du, 0xb1f55a5au, 0xb088e9b0u, 0x31ecb7b5u,
    0xb0a8706fu, 0xb1ea55fcu, 0xb214b2fbu, 0x304d590du, 0x3227390fu, 0xb119522cu, 0xb2651b52u, 0xb1bd8aeau,
    0xb205459fu, 0xb23abdc9u, 0xb2496660u, 0x311228bdu, 0x31d9ef2du, 0xb262089cu, 0x323de86au, 0xb248762du,
    0xb08f7168u, 0x31828832u, 0xb256782au, 0x311ff619u, 0xb1d2d743u, 0xb0bf0472u, 0xb25f9582u, 0x32784e81u,
    0x310717b3u, 0x326c009du, 0xb2488876u, 0xb1fbffb1u, 0xb17481f5u, 0x3226dd26u, 0xb213aa59u, 0x314d33f9u,
    0x31ab013au, 0x326a793eu, 0x32139c7au, 0x3160f87du, 0x3166c52du, 0x31b6b288u, 0x31f5743du, 0xb26876ddu,
    0x312ef402u, 0xb151890bu, 0x31bba8f5u, 0x30fbd7e2u, 0xb15f540fu, 0xb19be56cu, 0x31a3d163u, 0x31b66174u,
    0x320c1426u, 0xb1a4e96eu, 0x31f6cc5au, 0xb03a57b3u, 0x32621171u, 0x31a26a2bu, 0xb21e81f7u, 0xb25a3f7au,
    0x324bf985u, 0xb1dd48cdu, 0x323e5bb1u, 0xb1ba84c2u, 0xb18cbef6u, 0x31b3161du, 0xb2738879u, 0xb208203au,
    0xb263370au, 0xb1c86194u, 0x32493110u, 0x31736b43u, 0xb0ac7242u, 0xb1a541f9u, 0xb24b252bu, 0x3223f700u,
    0xafcacbb4u, 0x327cd7adu, 0x3190be7eu, 0xb20cde1au, 0x32700ebdu, 0x32262c69u, 0xb1feba18u, 0xb2593a6bu,
    0xb09f1daau, 0x32146d5cu, 0xb1d0727bu, 0xb2717890u, 0xb2029787u, 0xb20a79e0u, 0x30468cc2u, 0xb27ff220u,
    0xb2050f90u, 0x318023ccu, 0x30f8145cu, 0x325be9edu, 0x31cf1e65u, 0xb25c9ea8u, 0x2fafe94au, 0xb2f7a007u,
    0xb1968bc0u, 0x3225cc68u, 0xb2a16d93u, 0xb2c79ba6u, 0x32d1cdf4u, 0xb1e52ebcu, 0xb2ea8caeu, 0xb2f11eb3u,
    0x2f94aa0cu, 0xb2fe6294u, 0x324a3991u, 0xb1325b41u, 0xb2ad2b36u, 0xb2ff8330u, 0x32bd3efcu, 0x32ec43d5u,
    0x31fd357cu, 0x320974c2u, 0x32131335u, 0x31cd73c2u, 0x326cf92eu, 0x32ffda2au, 0x320e2786u, 0xb2031200u,
    0x324e081bu, 0xb2031ed6u, 0x3212556eu, 0x3102df76u, 0xb2482818u, 0x32fc8393u, 0x32131efau, 0x3285430fu,
    0x32e89b12u, 0x3276c0f0u, 0xb29bd4f7u, 0xb1be6fd4u, 0x323891d3u, 0xb23a246cu, 0xb289bfd9u, 0x327612a9u,
    0xb2ab0ef4u, 0x3210ffceu, 0xb23dbc52u, 0x30b28995u, 0x31c73878u, 0x3119b751u, 0x3248e8f7u, 0x31ae1e63u,
    0xb2da9d5eu, 0x323bd7bfu, 0x31ffff0bu, 0xb27119beu, 0x32ef1570u, 0x323d65ecu, 0xb2d6e90cu, 0xb1d7c8c5u,
    0x32c4672cu, 0x32a1f80cu, 0x325739ceu, 0x32667761u, 0xb26c7427u, 0x32b53aabu, 0x318aa239u, 0xb2efd03fu,
    0xb209f827u, 0xb2a291d9u, 0x32619dc8u, 0xb00c05e9u, 0x3236eb77u, 0x32c3026fu, 0xb13f4bc9u, 0x3287a345u,
    0xb29a43a5u, 0xb26ccc90u, 0xb20ccd6cu, 0x32dd40bdu, 0xb1f30317u, 0xb2be90e7u, 0x3239af32u, 0xb19145deu,
    0x32d359f4u, 0x2f9c71deu, 0x325d82edu, 0xb2feb66eu, 0x32b24167u, 0x32723124u, 0xb2b78771u, 0x31523233u,
};

__device__ __forceinline__ void ds_two_sum(float a, float b, float& s, float& e) {
    s = a + b;
    const float bb = s - a;
    e = (a - (s - bb)) + (b - bb);
}
__device__ __forceinline__ void ds_two_prod(float a, float b, float& p, float& e) {
    p = a * b;
    e = fmaf(a, b, -p);
}
// Every real within rel*zh of zh + zl (zh > 0, normal) rounds to zh.
__device__ __forceinline__ bool ds_settled(float zh, float zl, float rel) {
    const uint32_t u = __float_as_uint(zh);
    const float nb = __uint_as_float(zl < 0.0f ? u - 1u : u + 1u);
    return fabsf(zl) + rel * zh < fabsf(nb - zh) * 0.5f;
}
__device__ __forceinline__ float ds_tab(const uint32_t* t, int i) { return __uint_as_float(t[i]); }

// Branch-free, so a caller's independent evaluations interleave; false = take the double routine.
__device__ __forceinline__ bool ds_exp_fast(float xi, float& y) {
    const bool dom = fabsf(xi) <= 87.0f;
    const float x = dom ? xi : 0.0f;
    const float kf = rintf(x * __uint_as_float(0x42b8aa3bu));     // x * 64 / ln2
    const int k = (int)kf;
    const float c1 = __uint_as_float(0x3c316000u), c2 = __uint_as_float(0x3690bfbfu),
                c3 = __uint_as_float(0xaa630865u);                 // ln2/64 = c1 + c2 + c3
    const float rh0 = x - kf * c1;                                 // both steps exact
    float ph, pl, rh, rl;
    ds_two_prod(kf, c2, ph, pl);
    ds_two_sum(rh0, -ph, rh, rl);
    rl = rl - (pl + kf * c3);
    ds_two_sum(rh, rl, rh, rl);                                    // r = rh + rl, |r| <= ln2/128
    float qh, ql, eh, el;
    ds_two_prod(rh, rh, qh, ql);
    const float t = rh * qh * (0.16666667f + rh * (0.041666668f + rh * 0.008333334f));
    ds_two_sum(rh, 0.5f * qh, eh, el);                             // e^r - 1 = eh + el
    el = el + (t + (0.5f * ql + (rh * rl + rl)));
    const float th = ds_tab(kDsExpHi, k & 63), tl = ds_tab(kDsExpLo, k & 63);
    float p2h, p2l, yh, yl, zh, zl;
    ds_two_prod(th, eh, p2h, p2l);
    ds_two_sum(th, p2h, yh, yl);
    yl = yl + (tl + (p2l + (th * el + tl * eh)));
    ds_two_sum(yh, yl, zh, zl);
    y = ldexpf(zh, k >> 6);
    return dom & ds_settled(zh, zl, 0x1p-43f);  // `&`: no branch
}

__device__ __forceinline__ bool ds_log1p_fast(float xi, float& y) {
    const bool dom = xi >= 0x1p-60f && xi <= 0x1p100f;
    const float x = dom ? xi : 1.0f;
    float uh, ul;
    ds_two_sum(1.0f, x, uh, ul);                                   // 1 + x = uh + ul exactly
    const uint32_t bu = __float_as_uint(uh);
    const int m = (int)(bu >> 23) - 127, j = (int)((bu >> 15) & 255u);
    const float f = __uint_as_float((bu & 0x007fffffu) | 0x3f800000u), r = ds_tab(kDsLogR, j);
    float ph, pl, sh, sl;
    ds_two_prod(f, r, ph, pl);
    ds_two_sum(ph - 1.0f, pl, sh, sl);                             // f r - 1, ph - 1 exact
    sl = sl + ldexpf(ul, -m) * r;                                  // s = (1 + x) 2^-m r - 1
    ds_two_sum(sh, sl, sh, sl);
    float qh, ql, lh, ll;
    ds_two_prod(sh, sh, qh, ql);
    ql = ql + 2.0f * sh * sl;
    const float p3 = sh * qh *
        (0.33333334f + sh * (-0.25f + sh * (0.2f + sh * (-0.16666667f + sh * 0.14285715f))));
    ds_two_sum(sh, -0.5f * qh, lh, ll);                            // log1p(s) = lh + ll
    ll = ll + (p3 + (sl - 0.5f * ql));
    const float mf = (float)m, l2h = __uint_as_float(0x3f317200u),
                l2l = __uint_as_float(0x35bfbe8eu), l2l2 = __uint_as_float(0x29779abdu);
    float bh, bl, a0, e0, a1, e1, zh, zl;
    ds_two_prod(mf, l2l, bh, bl);
    ds_two_sum(mf * l2h, ds_tab(kDsLogHi, j), a0, e0);             // m ln2 + -log(R_j) + log1p(s)
    ds_two_sum(a0, lh, a1, e1);
    const float lo = e1 + (e0 + (ll + (bh + (ds_tab(kDsLogLo, j) + (bl + mf * l2l2)))));
    ds_two_sum(a1, lo, zh, zl);
    y = zh;
    return dom & ds_settled(zh, zl, 0x1p-38f);
}

__device__ __attribute__((noinline)) float ds_exp(float x) {
    float y;
    return ds_exp_fast(x, y) ? y : ds_exp_ref(x);
}
__device__ __attribute__((noinline)) float ds_log1p(float x) {
    float y;
    return ds_log1p_fast(x, y) ? y : ds_log1p_ref(x);
}
// N independent values in place: every fast path first, then the rare double routines.
// (One branch for all N, so the N fast paths interleave ahead of it.)

/* score: 0 sigmoid, 1 sqrtsoftplus. The sqrtsoftplus branch is the double routine
 * (exp/log1p in double, then sqrtf, linear above 20) -- bit-identical to
 * router_scored_topk's ds_exp_ref/ds_log1p_ref path, whose fast tables are verified
 * bit-equal to it. */
__device__ __forceinline__ float r4d_router_score(float x, int score) {
    if (score == 1) return sqrtf(x > 20.0f ? x : ds_log1p(ds_exp(x)));
    return r4d_fast_sigmoid(x);
}
/* Normalisation total in router_scored_topk's round order for sqrtsoftplus (its
 * sequential readlane sum); the wave butterfly for sigmoid, as before. */
__device__ __forceinline__ float r4d_router_total(float chosen, int k, int score) {
    if (score == 1) {
        float t = 0.0f;
        for (int j = 0; j < k; ++j) t += __int_as_float(__builtin_amdgcn_readlane(__float_as_int(chosen), j));
        return t;
    }
    return r4d_wave_sum(chosen);
}
__device__ __forceinline__ uint32_t router_rank_u32(float rank) {
    if (rank != rank) return 0u;
    uint32_t u = __float_as_uint(rank);
    if (u == 0x80000000u) u = 0u;
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ uint32_t u32_max(uint32_t a, uint32_t b) { return a > b ? a : b; }
__device__ __forceinline__ uint32_t u32_max3(uint32_t a, uint32_t b, uint32_t c) {
    return u32_max(u32_max(a, b), c);
}
__device__ __forceinline__ uint32_t u32_max4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    return u32_max(u32_max(a, b), u32_max(c, d));
}

__device__ __forceinline__ uint32_t r4d_wave_max_u32(uint32_t v) {
    uint32_t o = r4d_xor_lane_u32<16>(v);
    v = v > o ? v : o;
    o = r4d_xor_lane_u32<8>(v);
    v = v > o ? v : o;
    o = r4d_xor_lane_u32<4>(v);
    v = v > o ? v : o;
    o = r4d_xor_lane_u32<2>(v);
    v = v > o ? v : o;
    o = r4d_xor_lane_u32<1>(v);
    v = v > o ? v : o;
    return v;
}

__device__ __forceinline__ uint32_t r4d_wave_min_u32(uint32_t v) {
    uint32_t o = r4d_xor_lane_u32<16>(v);
    v = v < o ? v : o;
    o = r4d_xor_lane_u32<8>(v);
    v = v < o ? v : o;
    o = r4d_xor_lane_u32<4>(v);
    v = v < o ? v : o;
    o = r4d_xor_lane_u32<2>(v);
    v = v < o ? v : o;
    o = r4d_xor_lane_u32<1>(v);
    v = v < o ? v : o;
    return v;
}

/* Branchless wave32 bitonic sort helpers on DPP row_xmask (steps 1..8) and v_permlanex16 (16). */
template <int SIZE, int STEP>
__device__ __forceinline__ uint32_t r4d_bitonic_step_u32_desc(uint32_t v, int lane) {
    const uint32_t o = r4d_xor_lane_u32<STEP>(v);
    const bool want_max = ((lane & SIZE) == 0) ^ ((lane & STEP) != 0);
    return want_max ? (v > o ? v : o) : (v < o ? v : o);
}

__device__ __forceinline__ uint32_t r4d_bitonic_sort_u32_desc(uint32_t v, int lane) {
    v = r4d_bitonic_step_u32_desc<2, 1>(v, lane);
    v = r4d_bitonic_step_u32_desc<4, 2>(v, lane);
    v = r4d_bitonic_step_u32_desc<4, 1>(v, lane);
    v = r4d_bitonic_step_u32_desc<8, 4>(v, lane);
    v = r4d_bitonic_step_u32_desc<8, 2>(v, lane);
    v = r4d_bitonic_step_u32_desc<8, 1>(v, lane);
    v = r4d_bitonic_step_u32_desc<16, 8>(v, lane);
    v = r4d_bitonic_step_u32_desc<16, 4>(v, lane);
    v = r4d_bitonic_step_u32_desc<16, 2>(v, lane);
    v = r4d_bitonic_step_u32_desc<16, 1>(v, lane);
    v = r4d_bitonic_step_u32_desc<32, 16>(v, lane);
    v = r4d_bitonic_step_u32_desc<32, 8>(v, lane);
    v = r4d_bitonic_step_u32_desc<32, 4>(v, lane);
    v = r4d_bitonic_step_u32_desc<32, 2>(v, lane);
    v = r4d_bitonic_step_u32_desc<32, 1>(v, lane);
    return v;
}

/* Compare-exchange pair (rk DESC, e ASC) for deterministic lowest-index tie-breaking. */
template <int SIZE, int STEP, bool FINAL_STAGE = false>
__device__ __forceinline__ void r4d_bitonic_step_pair_desc(uint32_t& rk, uint32_t& e, int lane) {
    const uint32_t ork = r4d_xor_lane_u32<STEP>(rk);
    const uint32_t oe  = r4d_xor_lane_u32<STEP>(e);
    const bool want_better = FINAL_STAGE ? ((lane & STEP) == 0)
                                         : (((lane & SIZE) == 0) ^ ((lane & STEP) != 0));
    const bool self_better = (rk > ork) || (rk == ork && e < oe);
    const bool take_other  = want_better ? !self_better : self_better;
    rk = take_other ? ork : rk;
    e  = take_other ? oe  : e;
}

/* 16-lane pure-DPP sort on lanes 0..15 (no v_permlanex16): used whenever <= 16 candidates survive. */
__device__ __forceinline__ void r4d_bitonic_sort_pair_16(uint32_t& rk, uint32_t& e, int lane) {
    r4d_bitonic_step_pair_desc<2, 1>(rk, e, lane);
    r4d_bitonic_step_pair_desc<4, 2>(rk, e, lane);
    r4d_bitonic_step_pair_desc<4, 1>(rk, e, lane);
    r4d_bitonic_step_pair_desc<8, 4>(rk, e, lane);
    r4d_bitonic_step_pair_desc<8, 2>(rk, e, lane);
    r4d_bitonic_step_pair_desc<8, 1>(rk, e, lane);
    r4d_bitonic_step_pair_desc<16, 8, true>(rk, e, lane);
    r4d_bitonic_step_pair_desc<16, 4, true>(rk, e, lane);
    r4d_bitonic_step_pair_desc<16, 2, true>(rk, e, lane);
    r4d_bitonic_step_pair_desc<16, 1, true>(rk, e, lane);
}

__device__ __forceinline__ void r4d_bitonic_sort_pair_32(uint32_t& rk, uint32_t& e, int lane) {
    r4d_bitonic_step_pair_desc<2, 1>(rk, e, lane);
    r4d_bitonic_step_pair_desc<4, 2>(rk, e, lane);
    r4d_bitonic_step_pair_desc<4, 1>(rk, e, lane);
    r4d_bitonic_step_pair_desc<8, 4>(rk, e, lane);
    r4d_bitonic_step_pair_desc<8, 2>(rk, e, lane);
    r4d_bitonic_step_pair_desc<8, 1>(rk, e, lane);
    r4d_bitonic_step_pair_desc<16, 8>(rk, e, lane);
    r4d_bitonic_step_pair_desc<16, 4>(rk, e, lane);
    r4d_bitonic_step_pair_desc<16, 2>(rk, e, lane);
    r4d_bitonic_step_pair_desc<16, 1>(rk, e, lane);
    r4d_bitonic_step_pair_desc<32, 16, true>(rk, e, lane);
    r4d_bitonic_step_pair_desc<32, 8, true>(rk, e, lane);
    r4d_bitonic_step_pair_desc<32, 4, true>(rk, e, lane);
    r4d_bitonic_step_pair_desc<32, 2, true>(rk, e, lane);
    r4d_bitonic_step_pair_desc<32, 1, true>(rk, e, lane);
}

/* Compare-exchange pair (key ASC, slot ASC) for stable M=1 expert scatter in wave registers. */
template <int SIZE, int STEP, bool FINAL_STAGE = false>
__device__ __forceinline__ void r4d_bitonic_step_pair_asc(uint32_t& key, uint32_t& slot, int lane) {
    const uint32_t ok = r4d_xor_lane_u32<STEP>(key);
    const uint32_t os = r4d_xor_lane_u32<STEP>(slot);
    const bool want_smaller = FINAL_STAGE ? ((lane & STEP) == 0)
                                          : (((lane & SIZE) == 0) ^ ((lane & STEP) != 0));
    const bool self_smaller = (key < ok) || (key == ok && slot < os);
    const bool take_other   = want_smaller ? !self_smaller : self_smaller;
    key  = take_other ? ok : key;
    slot = take_other ? os : slot;
}

__device__ __forceinline__ void r4d_bitonic_sort_pair_32_asc(uint32_t& key, uint32_t& slot,
                                                             int lane) {
    r4d_bitonic_step_pair_asc<2, 1>(key, slot, lane);
    r4d_bitonic_step_pair_asc<4, 2>(key, slot, lane);
    r4d_bitonic_step_pair_asc<4, 1>(key, slot, lane);
    r4d_bitonic_step_pair_asc<8, 4>(key, slot, lane);
    r4d_bitonic_step_pair_asc<8, 2>(key, slot, lane);
    r4d_bitonic_step_pair_asc<8, 1>(key, slot, lane);
    r4d_bitonic_step_pair_asc<16, 8>(key, slot, lane);
    r4d_bitonic_step_pair_asc<16, 4>(key, slot, lane);
    r4d_bitonic_step_pair_asc<16, 2>(key, slot, lane);
    r4d_bitonic_step_pair_asc<16, 1>(key, slot, lane);
    r4d_bitonic_step_pair_asc<32, 16, true>(key, slot, lane);
    r4d_bitonic_step_pair_asc<32, 8, true>(key, slot, lane);
    r4d_bitonic_step_pair_asc<32, 4, true>(key, slot, lane);
    r4d_bitonic_step_pair_asc<32, 2, true>(key, slot, lane);
    r4d_bitonic_step_pair_asc<32, 1, true>(key, slot, lane);
}

/* Load bias[0..ne-1] (padded to 512 with zeros) cooperatively into LDS once per workgroup. */
template <uint32_t NW, bool OPT_BIAS = false>
__device__ __forceinline__ void r4d_router_stage_bias(float* __restrict__ s_bias, const float* bias,
                                                      long bp, int ne, uint32_t tid) {
    constexpr uint32_t kStride = NW * 32u;
    if constexpr (OPT_BIAS) {
        if (!bias) {
            for (uint32_t e = tid; e < kMaxExpert; e += kStride) s_bias[e] = 0.0f;
            return;
        }
    }
    if (bp == 1) {
        for (uint32_t e = tid; e < kMaxExpert; e += kStride)
            s_bias[e] = (e < (uint32_t)ne) ? bias[e] : 0.0f;
    } else {
        for (uint32_t e = tid; e < kMaxExpert; e += kStride)
            s_bias[e] = (e < (uint32_t)ne) ? bias[(long)e * bp] : 0.0f;
    }
}

/* Two-level register max tree over a lane's OWN ranks (OWN=9: 3x3, e = idx*32 + lane; OWN=16:
 * 4x4, e = (idx>>2)*128 + lane*4 + (idx&3)). Only the single winning lane pops one entry and
 * updates its 3/4-element group and lmax per top-k step, with strictly constant O(k) latency
 * regardless of logit/bias skew and low SGPR/VGPR footprint. */
template <int OWN, bool STRIDE32 = false>
struct RouterRankTree {
    static_assert(OWN == 9 || OWN == 16, "supported lane ownership");
    static constexpr int G = (OWN == 9) ? 3 : 4;
    uint32_t g[G];
    uint32_t lmax;

    __device__ __forceinline__ static uint32_t elem_of(int idx, int lane) {
        if constexpr (OWN == 16 && !STRIDE32)
            return ((uint32_t)(idx >> 2) << 7) | ((uint32_t)lane << 2) | (uint32_t)(idx & 3);
        else
            return (uint32_t)lane + 32u * (uint32_t)idx;
    }

    __device__ __forceinline__ void init(const uint32_t (&rk)[OWN]) {
        if constexpr (OWN == 9) {
            g[0] = u32_max3(rk[0], rk[1], rk[2]);
            g[1] = u32_max3(rk[3], rk[4], rk[5]);
            g[2] = u32_max3(rk[6], rk[7], rk[8]);
            lmax = u32_max3(g[0], g[1], g[2]);
        } else {
            g[0] = u32_max4(rk[0], rk[1], rk[2], rk[3]);
            g[1] = u32_max4(rk[4], rk[5], rk[6], rk[7]);
            g[2] = u32_max4(rk[8], rk[9], rk[10], rk[11]);
            g[3] = u32_max4(rk[12], rk[13], rk[14], rk[15]);
            lmax = u32_max4(g[0], g[1], g[2], g[3]);
        }
    }

    __device__ __forceinline__ int find_first(const uint32_t (&rk)[OWN], uint32_t best) const {
        if constexpr (OWN == 9) {
            if (g[0] == best) return rk[0] == best ? 0 : rk[1] == best ? 1 : 2;
            if (g[1] == best) return rk[3] == best ? 3 : rk[4] == best ? 4 : 5;
            return rk[6] == best ? 6 : rk[7] == best ? 7 : 8;
        } else {
            if (g[0] == best)
                return rk[0] == best ? 0 : rk[1] == best ? 1 : rk[2] == best ? 2 : 3;
            if (g[1] == best)
                return rk[4] == best ? 4 : rk[5] == best ? 5 : rk[6] == best ? 6 : 7;
            if (g[2] == best)
                return rk[8] == best ? 8 : rk[9] == best ? 9 : rk[10] == best ? 10 : 11;
            return rk[12] == best ? 12 : rk[13] == best ? 13 : rk[14] == best ? 14 : 15;
        }
    }

    __device__ __forceinline__ int pop_first(uint32_t (&rk)[OWN], const float (&p)[OWN],
                                             uint32_t best, float& vp) {
        int idx;
        if constexpr (OWN == 9) {
            if (g[0] == best) {
                if (rk[0] == best)      { idx = 0; vp = p[0]; rk[0] = 0u; }
                else if (rk[1] == best) { idx = 1; vp = p[1]; rk[1] = 0u; }
                else                    { idx = 2; vp = p[2]; rk[2] = 0u; }
                g[0] = u32_max3(rk[0], rk[1], rk[2]);
            } else if (g[1] == best) {
                if (rk[3] == best)      { idx = 3; vp = p[3]; rk[3] = 0u; }
                else if (rk[4] == best) { idx = 4; vp = p[4]; rk[4] = 0u; }
                else                    { idx = 5; vp = p[5]; rk[5] = 0u; }
                g[1] = u32_max3(rk[3], rk[4], rk[5]);
            } else {
                if (rk[6] == best)      { idx = 6; vp = p[6]; rk[6] = 0u; }
                else if (rk[7] == best) { idx = 7; vp = p[7]; rk[7] = 0u; }
                else                    { idx = 8; vp = p[8]; rk[8] = 0u; }
                g[2] = u32_max3(rk[6], rk[7], rk[8]);
            }
            lmax = u32_max3(g[0], g[1], g[2]);
        } else {
            if (g[0] == best) {
                if (rk[0] == best)      { idx = 0;  vp = p[0];  rk[0]  = 0u; }
                else if (rk[1] == best) { idx = 1;  vp = p[1];  rk[1]  = 0u; }
                else if (rk[2] == best) { idx = 2;  vp = p[2];  rk[2]  = 0u; }
                else                    { idx = 3;  vp = p[3];  rk[3]  = 0u; }
                g[0] = u32_max4(rk[0], rk[1], rk[2], rk[3]);
            } else if (g[1] == best) {
                if (rk[4] == best)      { idx = 4;  vp = p[4];  rk[4]  = 0u; }
                else if (rk[5] == best) { idx = 5;  vp = p[5];  rk[5]  = 0u; }
                else if (rk[6] == best) { idx = 6;  vp = p[6];  rk[6]  = 0u; }
                else                    { idx = 7;  vp = p[7];  rk[7]  = 0u; }
                g[1] = u32_max4(rk[4], rk[5], rk[6], rk[7]);
            } else if (g[2] == best) {
                if (rk[8] == best)      { idx = 8;  vp = p[8];  rk[8]  = 0u; }
                else if (rk[9] == best) { idx = 9;  vp = p[9];  rk[9]  = 0u; }
                else if (rk[10] == best){ idx = 10; vp = p[10]; rk[10] = 0u; }
                else                    { idx = 11; vp = p[11]; rk[11] = 0u; }
                g[2] = u32_max4(rk[8], rk[9], rk[10], rk[11]);
            } else {
                if (rk[12] == best)     { idx = 12; vp = p[12]; rk[12] = 0u; }
                else if (rk[13] == best){ idx = 13; vp = p[13]; rk[13] = 0u; }
                else if (rk[14] == best){ idx = 14; vp = p[14]; rk[14] = 0u; }
                else                    { idx = 15; vp = p[15]; rk[15] = 0u; }
                g[3] = u32_max4(rk[12], rk[13], rk[14], rk[15]);
            }
            lmax = u32_max4(g[0], g[1], g[2], g[3]);
        }
        return idx;
    }

    __device__ __forceinline__ int pick_win_lane(const uint32_t (&rk)[OWN], uint32_t best,
                                                 int lane) const {
        const uint32_t mask = __builtin_amdgcn_ballot_w32(lmax == best);
        if ((mask & (mask - 1u)) == 0u) return __builtin_ctz(mask);
        if constexpr (OWN == 16 && !STRIDE32) {
            /* Chunks c=0..3 partition [0..511] into disjoint 128-expert ranges and within each
             * chunk lane l owns [c*128+4l .. c*128+4l+3], so the lowest-index tie winner is always
             * the lowest lane in the lowest chunk containing best. */
            const uint32_t m0 = __builtin_amdgcn_ballot_w32(g[0] == best);
            if (m0 != 0u) return __builtin_ctz(m0);
            const uint32_t m1 = __builtin_amdgcn_ballot_w32(g[1] == best);
            if (m1 != 0u) return __builtin_ctz(m1);
            const uint32_t m2 = __builtin_amdgcn_ballot_w32(g[2] == best);
            return (m2 != 0u) ? __builtin_ctz(m2) : __builtin_ctz(mask);
        } else {
            const uint32_t cand_e =
                (lmax == best) ? elem_of(find_first(rk, best), lane) : 0xFFFFFFFFu;
            return (int)(r4d_wave_min_u32(cand_e) & 31u);
        }
    }
};

/* Wave32 threshold-filtered bitonic top-k for latency-sensitive decode GEMV and M=1 scatter. */
template <int OWN>
__device__ __forceinline__ int r4d_router_topk_from_rk(uint32_t (&rk)[OWN],
                                                       uint32_t* __restrict__ cand_rk,
                                                       uint32_t* __restrict__ cand_e, int k,
                                                       int lane) {
    static_assert(OWN == 9 || OWN == 16, "supported lane ownership");
    uint32_t lmax;
    if constexpr (OWN == 9) {
        lmax = u32_max3(u32_max3(rk[0], rk[1], rk[2]), u32_max3(rk[3], rk[4], rk[5]),
                        u32_max3(rk[6], rk[7], rk[8]));
    } else {
        lmax = u32_max4(u32_max4(rk[0], rk[1], rk[2], rk[3]),
                        u32_max4(rk[4], rk[5], rk[6], rk[7]),
                        u32_max4(rk[8], rk[9], rk[10], rk[11]),
                        u32_max4(rk[12], rk[13], rk[14], rk[15]));
    }
    const uint32_t sorted_lm = r4d_bitonic_sort_u32_desc(lmax, lane);
    const int t_lane = (k < 32) ? k : 31;
    const uint32_t T = (uint32_t)__builtin_amdgcn_readlane((int)sorted_lm, t_lane);

    if (T > 0u) {
        uint32_t c_gt = 0u;
#pragma unroll
        for (int i = 0; i < OWN; ++i) c_gt += (rk[i] > T) ? 1u : 0u;
        const uint32_t incl_gt = r4d_wave_prefix_u32(c_gt, lane);
        const uint32_t total_gt = (uint32_t)__builtin_amdgcn_readlane((int)incl_gt, 31);
        if (total_gt <= 32u) {
            uint32_t pos = incl_gt - c_gt;
            if constexpr (OWN == 16) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t v = rk[c * 4 + j];
                        if (v > T) {
                            cand_rk[pos] = v;
                            cand_e[pos]  = (uint32_t)(c * 128 + lane * 4 + j);
                            ++pos;
                        }
                    }
                }
            } else {
#pragma unroll
                for (int i = 0; i < 9; ++i) {
                    const uint32_t v = rk[i];
                    if (v > T) {
                        cand_rk[pos] = v;
                        cand_e[pos]  = (uint32_t)(i * 32 + lane);
                        ++pos;
                    }
                }
            }
            uint32_t n_cand = total_gt;
            if (n_cand < (uint32_t)k) {
                if constexpr (OWN == 16) {
                    for (int c = 0; c < 4 && n_cand < (uint32_t)k; ++c) {
                        const uint32_t eq0 = (rk[c * 4 + 0] == T) ? 1u : 0u;
                        const uint32_t eq1 = (rk[c * 4 + 1] == T) ? 1u : 0u;
                        const uint32_t eq2 = (rk[c * 4 + 2] == T) ? 1u : 0u;
                        const uint32_t eq3 = (rk[c * 4 + 3] == T) ? 1u : 0u;
                        const uint32_t ceq = eq0 + eq1 + eq2 + eq3;
                        if (__builtin_amdgcn_ballot_w32(ceq != 0u) == 0u) continue;
                        const uint32_t inc = r4d_wave_prefix_u32(ceq, lane);
                        const uint32_t tot = (uint32_t)__builtin_amdgcn_readlane((int)inc, 31);
                        uint32_t ep = n_cand + inc - ceq;
                        if (eq0 && ep < (uint32_t)k) {
                            cand_rk[ep] = T;
                            cand_e[ep]  = (uint32_t)(c * 128 + lane * 4 + 0);
                            ++ep;
                        }
                        if (eq1 && ep < (uint32_t)k) {
                            cand_rk[ep] = T;
                            cand_e[ep]  = (uint32_t)(c * 128 + lane * 4 + 1);
                            ++ep;
                        }
                        if (eq2 && ep < (uint32_t)k) {
                            cand_rk[ep] = T;
                            cand_e[ep]  = (uint32_t)(c * 128 + lane * 4 + 2);
                            ++ep;
                        }
                        if (eq3 && ep < (uint32_t)k) {
                            cand_rk[ep] = T;
                            cand_e[ep]  = (uint32_t)(c * 128 + lane * 4 + 3);
                            ++ep;
                        }
                        n_cand += tot;
                    }
                } else {
                    for (int i = 0; i < 9 && n_cand < (uint32_t)k; ++i) {
                        const uint32_t m = __builtin_amdgcn_ballot_w32(rk[i] == T);
                        if (m == 0u) continue;
                        const uint32_t below =
                            (uint32_t)__builtin_popcount(m & ((1u << (uint32_t)lane) - 1u));
                        const uint32_t ep = n_cand + below;
                        if (rk[i] == T && ep < (uint32_t)k) {
                            cand_rk[ep] = T;
                            cand_e[ep]  = (uint32_t)(i * 32 + lane);
                        }
                        n_cand += (uint32_t)__builtin_popcount(m);
                    }
                }
                if (n_cand > (uint32_t)k) n_cand = (uint32_t)k;
            }
            /* Drain intra-wave LDS writes before cross-lane candidate reads (no workgroup barrier). */
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
#if defined(__GFX12__)
            asm volatile("s_wait_dscnt 0" ::: "memory");
#endif
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
            uint32_t my_rk = ((uint32_t)lane < n_cand) ? cand_rk[lane] : 0u;
            uint32_t my_e  = ((uint32_t)lane < n_cand) ? cand_e[lane]  : 0xFFFFFFFFu;
            if (n_cand <= 16u) r4d_bitonic_sort_pair_16(my_rk, my_e, lane);
            else               r4d_bitonic_sort_pair_32(my_rk, my_e, lane);
            return (lane < k) ? (int)my_e : 0;
        }
    }

    /* Rare fallback for T == 0 (all-NaN / tiny ne) or > 32 elements strictly above T. */
    int mine_e = 0;
    for (int j = 0; j < k; ++j) {
        uint32_t lm = 0u;
#pragma unroll
        for (int i = 0; i < OWN; ++i) lm = u32_max(lm, rk[i]);
        const uint32_t best = r4d_wave_max_u32(lm);
        uint32_t win_e = 0u;
        if (best != 0u) {
            uint32_t my_e = 0xFFFFFFFFu;
            if constexpr (OWN == 16) {
#pragma unroll
                for (int c = 3; c >= 0; --c) {
#pragma unroll
                    for (int r = 3; r >= 0; --r)
                        if (rk[c * 4 + r] == best) my_e = (uint32_t)(c * 128 + lane * 4 + r);
                }
            } else {
#pragma unroll
                for (int i = 8; i >= 0; --i)
                    if (rk[i] == best) my_e = (uint32_t)(i * 32 + lane);
            }
            win_e = r4d_wave_min_u32(my_e);
            if constexpr (OWN == 16) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
#pragma unroll
                    for (int r = 0; r < 4; ++r)
                        if ((uint32_t)(c * 128 + lane * 4 + r) == win_e) rk[c * 4 + r] = 0u;
                }
            } else {
#pragma unroll
                for (int i = 0; i < 9; ++i)
                    if ((uint32_t)(i * 32 + lane) == win_e) rk[i] = 0u;
            }
        }
        if (lane == j) mine_e = (int)win_e;
    }
    return mine_e;
}

/* Shared RouterRankTree top-k selection + r4d_wave_sum normalisation + ids/weights store. */
template <int OWN, bool STRIDE32 = false>
__device__ __forceinline__ int r4d_router_select_tree_store(
    uint32_t (&rk)[OWN], const float (&p)[OWN], int* __restrict__ ids, float* __restrict__ weights,
    long ip, long wp, int r, int k, int norm, float factor, int lane, int score = 0) {
    RouterRankTree<OWN, STRIDE32> tree;
    tree.init(rk);

    int mine_e = 0;
    float chosen = 0.0f;
    for (int j = 0; j < k; ++j) {
        const uint32_t best = r4d_wave_max_u32(tree.lmax);
        uint32_t win_e = 0u;
        float win_p = 0.0f;
        if (best != 0u) {
            const int win_lane = tree.pick_win_lane(rk, best, lane);
            int idx = 0;
            float my_p = 0.0f;
            if (lane == win_lane) idx = tree.pop_first(rk, p, best, my_p);
            const int win_idx = __builtin_amdgcn_readlane(idx, win_lane);
            win_e = RouterRankTree<OWN, STRIDE32>::elem_of(win_idx, win_lane);
            win_p = __uint_as_float(
                (uint32_t)__builtin_amdgcn_readlane((int)__float_as_uint(my_p), win_lane));
        } else {
            win_p = __uint_as_float(
                (uint32_t)__builtin_amdgcn_readlane((int)__float_as_uint(p[0]), 0));
        }
        if (lane == j) {
            mine_e = (int)win_e;
            chosen = win_p;
        }
    }

    const float total = r4d_router_total(chosen, k, score);
    const float mult  = norm ? factor / (total + 1e-20f) : factor;
    if (lane < k) {
        ids[(long)r * ip + lane] = mine_e;
        weights[(long)r * wp + lane] = chosen * mult;
    }
    return mine_e;
}

/* Zero-LDS, zero-barrier stride-32 row select: preloads bias ahead of chain wait, issues all
 * coalesced 128B row logit loads before transcendentals, and selects top-k via RouterRankTree. */
template <int OWN>
__device__ __forceinline__ void r4d_router_load_bias_s32(const float* bias, long bp, int ne,
                                                         int lane, float (&b)[OWN]) {
    if (bp == 1) {
#pragma unroll
        for (int i = 0; i < OWN; ++i) {
            const int e = lane + 32 * i;
            b[i] = (e < ne) ? bias[e] : 0.0f;
        }
    } else {
#pragma unroll
        for (int i = 0; i < OWN; ++i) {
            const int e = lane + 32 * i;
            b[i] = (e < ne) ? bias[(long)e * bp] : 0.0f;
        }
    }
}

template <int OWN>
__device__ __forceinline__ int r4d_router_sigmoid_row_bias_s32(
    const float* logits, const float (&b)[OWN], int* __restrict__ ids,
    float* __restrict__ weights, long lp, long ip, long wp, int r, int ne, int k, int norm,
    float factor, int lane, int logit_bias = 0, int score = 0) {
    const float* row_lg = logits + (long)r * lp;
    float p[OWN];
    uint32_t rk[OWN];
#pragma unroll
    for (int i = 0; i < OWN; ++i) {
        const int e = lane + 32 * i;
        p[i] = row_lg[e < ne ? e : 0];
    }
#pragma unroll
    for (int i = 0; i < OWN; ++i) {
        const int e = lane + 32 * i;
        const float lv = p[i];
        p[i] = r4d_router_score(lv, score);
        rk[i] = (e < ne) ? router_rank_u32((logit_bias ? lv : p[i]) + b[i]) : 0u;
    }
    return r4d_router_select_tree_store<OWN, true>(rk, p, ids, weights, ip, wp, r, k, norm, factor,
                                                   lane, score);
}

/* Compute sigmoid + rank for one row from LDS-staged bias, select top-k via RouterRankTree. */
template <int OWN>
__device__ __forceinline__ int r4d_router_sigmoid_row_lds(
    const float* logits, const float* __restrict__ s_bias, int* __restrict__ ids,
    float* __restrict__ weights, long lp, long ip, long wp, int r, int ne, int k, int norm,
    float factor, int lane, int logit_bias = 0, int score = 0) {
    const float* row_lg = logits + (long)r * lp;
    float p[OWN];
    uint32_t rk[OWN];
    if constexpr (OWN == 16) {
        const bool aligned4 = ((((uintptr_t)logits & 15u) == 0u) && ((lp & 3) == 0) &&
                               ((ne & 3) == 0));
        if (aligned4) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int e0 = c * 128 + lane * 4;
                const float4 v = (e0 < ne) ? *(const float4*)(row_lg + e0)
                                           : make_float4(0.f, 0.f, 0.f, 0.f);
                p[c * 4 + 0] = v.x;
                p[c * 4 + 1] = v.y;
                p[c * 4 + 2] = v.z;
                p[c * 4 + 3] = v.w;
            }
        } else {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int e0 = c * 128 + lane * 4;
                p[c * 4 + 0] = (e0 + 0 < ne) ? row_lg[e0 + 0] : 0.f;
                p[c * 4 + 1] = (e0 + 1 < ne) ? row_lg[e0 + 1] : 0.f;
                p[c * 4 + 2] = (e0 + 2 < ne) ? row_lg[e0 + 2] : 0.f;
                p[c * 4 + 3] = (e0 + 3 < ne) ? row_lg[e0 + 3] : 0.f;
            }
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int e0 = c * 128 + lane * 4;
            const float4 bv = *(const float4*)(s_bias + e0);
            const float l0 = p[c * 4 + 0], l1 = p[c * 4 + 1];
            const float l2 = p[c * 4 + 2], l3 = p[c * 4 + 3];
            const float p0 = r4d_router_score(l0, score);
            const float p1 = r4d_router_score(l1, score);
            const float p2 = r4d_router_score(l2, score);
            const float p3 = r4d_router_score(l3, score);
            p[c * 4 + 0] = p0;
            p[c * 4 + 1] = p1;
            p[c * 4 + 2] = p2;
            p[c * 4 + 3] = p3;
            rk[c * 4 + 0] = (e0 + 0 < ne) ? router_rank_u32((logit_bias ? l0 : p0) + bv.x) : 0u;
            rk[c * 4 + 1] = (e0 + 1 < ne) ? router_rank_u32((logit_bias ? l1 : p1) + bv.y) : 0u;
            rk[c * 4 + 2] = (e0 + 2 < ne) ? router_rank_u32((logit_bias ? l2 : p2) + bv.z) : 0u;
            rk[c * 4 + 3] = (e0 + 3 < ne) ? router_rank_u32((logit_bias ? l3 : p3) + bv.w) : 0u;
        }
    } else {
#pragma unroll
        for (int i = 0; i < OWN; ++i) {
            const int e = lane + 32 * i;
            p[i] = (e < ne) ? row_lg[e] : 0.f;
        }
#pragma unroll
        for (int i = 0; i < OWN; ++i) {
            const int e = lane + 32 * i;
            const float lv = p[i];
            p[i] = r4d_router_score(lv, score);
            rk[i] = (e < ne) ? router_rank_u32((logit_bias ? lv : p[i]) + s_bias[e]) : 0u;
        }
    }
    return r4d_router_select_tree_store<OWN>(rk, p, ids, weights, ip, wp, r, k, norm, factor, lane, score);
}

/* Threshold-filtered bitonic row select from LDS-staged bias (used by skinny-M decode GEMV). */
template <int OWN>
__device__ __forceinline__ int r4d_router_sigmoid_row_bitonic(
    const float* logits, const float* __restrict__ s_bias, uint32_t* __restrict__ cand_rk,
    uint32_t* __restrict__ cand_e, int* __restrict__ ids, float* __restrict__ weights, long lp,
    long ip, long wp, int r, int ne, int k, int norm, float factor, int lane, int logit_bias = 0, int score = 0) {
    const float* row_lg = logits + (long)r * lp;
    uint32_t rk[OWN];
    if constexpr (OWN == 16) {
        const bool aligned4 = ((((uintptr_t)logits & 15u) == 0u) && ((lp & 3) == 0) &&
                               ((ne & 3) == 0));
        float4 lv[4];
        if (aligned4) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int e0 = c * 128 + lane * 4;
                lv[c] = (e0 < ne) ? *(const float4*)(row_lg + e0)
                                  : make_float4(0.f, 0.f, 0.f, 0.f);
            }
        } else {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int e0 = c * 128 + lane * 4;
                lv[c].x = (e0 + 0 < ne) ? row_lg[e0 + 0] : 0.f;
                lv[c].y = (e0 + 1 < ne) ? row_lg[e0 + 1] : 0.f;
                lv[c].z = (e0 + 2 < ne) ? row_lg[e0 + 2] : 0.f;
                lv[c].w = (e0 + 3 < ne) ? row_lg[e0 + 3] : 0.f;
            }
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int e0 = c * 128 + lane * 4;
            const float4 bv = *(const float4*)(s_bias + e0);
            const float r0 = logit_bias ? lv[c].x : r4d_router_score(lv[c].x, score);
            const float r1 = logit_bias ? lv[c].y : r4d_router_score(lv[c].y, score);
            const float r2 = logit_bias ? lv[c].z : r4d_router_score(lv[c].z, score);
            const float r3 = logit_bias ? lv[c].w : r4d_router_score(lv[c].w, score);
            rk[c * 4 + 0] = (e0 + 0 < ne) ? router_rank_u32(r0 + bv.x) : 0u;
            rk[c * 4 + 1] = (e0 + 1 < ne) ? router_rank_u32(r1 + bv.y) : 0u;
            rk[c * 4 + 2] = (e0 + 2 < ne) ? router_rank_u32(r2 + bv.z) : 0u;
            rk[c * 4 + 3] = (e0 + 3 < ne) ? router_rank_u32(r3 + bv.w) : 0u;
        }
    } else {
        float lv[OWN];
#pragma unroll
        for (int i = 0; i < OWN; ++i) {
            const int e = lane + 32 * i;
            lv[i] = (e < ne) ? row_lg[e] : 0.f;
        }
#pragma unroll
        for (int i = 0; i < OWN; ++i) {
            const int e = lane + 32 * i;
            const float rv = logit_bias ? lv[i] : r4d_router_score(lv[i], score);
            rk[i] = (e < ne) ? router_rank_u32(rv + s_bias[e]) : 0u;
        }
    }

    const int mine_e = r4d_router_topk_from_rk<OWN>(rk, cand_rk, cand_e, k, lane);
    const float chosen = (lane < k) ? r4d_router_score(row_lg[mine_e], score) : 0.0f;
    const float total  = r4d_router_total(chosen, k, score);
    const float mult   = norm ? factor / (total + 1e-20f) : factor;
    if (lane < k) {
        ids[(long)r * ip + lane] = mine_e;
        weights[(long)r * wp + lane] = chosen * mult;
    }
    return mine_e;
}

template <int OWN, class CH = R4dUnchained>
__global__ void __launch_bounds__(128) router_sigmoid_wave_kernel(
    const float* __restrict__ logits, const float* __restrict__ bias, int* __restrict__ ids,
    float* __restrict__ weights, long lp, long bp, long ip, long wp, int m, int ne, int k,
    int norm, float factor, int logit_bias) {
    const int lane = (int)(threadIdx.x & 31u);
    const int r = (int)(blockIdx.x * 4u + (threadIdx.x >> 5));
    float b[OWN];
    if (r < m) r4d_router_load_bias_s32<OWN>(bias, bp, ne, lane, b);
    if (CH::on) r4d_chain_wait_vec();
    if (r < m)
        (void)r4d_router_sigmoid_row_bias_s32<OWN>(logits, b, ids, weights, lp, ip, wp, r, ne, k,
                                                   norm, factor, lane, logit_bias);
    if (CH::on) r4d_chain_done();
}

template <uint32_t NW, bool MULTI = (NW == 32u)>
struct alignas(16) RouterScatterLds {
    static constexpr uint32_t kTiles = (kMaxExpert + NW * 32u - 1u) / (NW * 32u);
    /* Leading union shares dynamic LDS with s_last (byte 0, read before scatter starts),
     * per-wave candidate scratch (when !MULTI, aliased with run[]), M=1 parallel staging,
     * and the multi-row e[]/tk[]/run[] buffers. */
    union {
        struct {
            int32_t e[MULTI ? kScatterSmall : 1];
            int32_t tk[MULTI ? kScatterSmall : 1];
            union {
                int32_t run[kScatterSmall];
                struct {
                    uint32_t rk[MULTI ? 1u : NW][32];
                    uint32_t e[MULTI ? 1u : NW][32];
                } cand;
            } u;
        } gen;
        struct {
            alignas(16) uint32_t rk[kMaxExpert];
            alignas(16) float    p[kMaxExpert];
            uint32_t cand_rk[32];
            uint32_t cand_e[32];
            int32_t  pe[32];
            int32_t  carry;
        } m1;
    } work;
    alignas(16) float bias[kMaxExpert];
    int32_t cnt[kMaxExpert + 1];
    int32_t off[kMaxExpert + 1];
    int32_t wt[kTiles][NW];
    uint32_t multi;
};
static_assert(sizeof(RouterScatterLds<8u, false>) <= 32768, "NW=8 scatter LDS exceeds 32 KiB");
static_assert(sizeof(RouterScatterLds<16u, false>) <= 32768, "NW=16 single scatter LDS exceeds 32 KiB");
static_assert(sizeof(RouterScatterLds<16u, true>) <= 32768, "NW=16 multi scatter LDS exceeds 32 KiB");
static_assert(sizeof(RouterScatterLds<32u, true>) <= 32768, "NW=32 multi scatter LDS exceeds 32 KiB");

/* Parallel 2-barrier M == 1 fused top-k + stable counting sort: all NW waves compute sigmoid and
 * rank in parallel (2 experts/thread at NW=8), wave 0 runs threshold+bitonic top-k (reading only
 * the <= k winning probabilities from LDS) and sorts the <= 32 winning local expert placements
 * directly in wave registers (writing ids/weights/sorted/inv without a second barrier), and all
 * NW waves emit off[0..n_local-1] and cnt[0..n_local-1]. */
template <uint32_t NW, bool INV, bool MULTI, bool OPT_BIAS, bool PRELOAD_BIAS = false>
__device__ __forceinline__ void r4d_router_sigmoid_scatter_m1(
    RouterScatterLds<NW, MULTI>& sl, const float* logits, const float* bias, int* __restrict__ ids,
    float* __restrict__ weights, int32_t* __restrict__ sorted, int32_t* __restrict__ off,
    int32_t* __restrict__ cnt, uint16_t* __restrict__ gate, int32_t* __restrict__ inv, long bp,
    int ne, int n_local, int k, int norm, float factor, int base, Protect prot, uint32_t tid,
    uint32_t lane, uint32_t wave, int logit_bias = 0, float pre_bv0 = 0.0f, float pre_bv1 = 0.0f, int score = 0) {
    constexpr uint32_t kStride = NW * 32u;
    if constexpr (NW == 8u) {
        const uint32_t e0 = tid, e1 = tid + 256u;
        const float lv0 = (e0 < (uint32_t)ne) ? logits[e0] : 0.0f;
        const float lv1 = (e1 < (uint32_t)ne) ? logits[e1] : 0.0f;
        float bv0 = pre_bv0, bv1 = pre_bv1;
        if constexpr (!PRELOAD_BIAS) {
            bv0 = 0.0f;
            bv1 = 0.0f;
            if constexpr (OPT_BIAS) {
                if (bias) {
                    if (bp == 1) {
                        if (e0 < (uint32_t)ne) bv0 = bias[e0];
                        if (e1 < (uint32_t)ne) bv1 = bias[e1];
                    } else {
                        if (e0 < (uint32_t)ne) bv0 = bias[(long)e0 * bp];
                        if (e1 < (uint32_t)ne) bv1 = bias[(long)e1 * bp];
                    }
                }
            } else {
                if (bp == 1) {
                    if (e0 < (uint32_t)ne) bv0 = bias[e0];
                    if (e1 < (uint32_t)ne) bv1 = bias[e1];
                } else {
                    if (e0 < (uint32_t)ne) bv0 = bias[(long)e0 * bp];
                    if (e1 < (uint32_t)ne) bv1 = bias[(long)e1 * bp];
                }
            }
        }
        const float pv0 = (e0 < (uint32_t)ne) ? r4d_router_score(lv0, score) : 0.0f;
        const float pv1 = (e1 < (uint32_t)ne) ? r4d_router_score(lv1, score) : 0.0f;
        sl.work.m1.p[e0]  = pv0;
        sl.work.m1.p[e1]  = pv1;
        sl.work.m1.rk[e0] = (e0 < (uint32_t)ne) ? router_rank_u32((logit_bias ? lv0 : pv0) + bv0) : 0u;
        sl.work.m1.rk[e1] = (e1 < (uint32_t)ne) ? router_rank_u32((logit_bias ? lv1 : pv1) + bv1) : 0u;
    } else {
#pragma unroll
        for (uint32_t e = tid; e < kMaxExpert; e += kStride) {
            if (e < (uint32_t)ne) {
                const float lv = logits[e];
                float bv = 0.0f;
                if constexpr (OPT_BIAS) {
                    if (bias) bv = (bp == 1) ? bias[e] : bias[(long)e * bp];
                } else {
                    bv = (bp == 1) ? bias[e] : bias[(long)e * bp];
                }
                const float pv = r4d_router_score(lv, score);
                sl.work.m1.p[e]  = pv;
                sl.work.m1.rk[e] = router_rank_u32((logit_bias ? lv : pv) + bv);
            } else {
                sl.work.m1.p[e]  = 0.0f;
                sl.work.m1.rk[e] = 0u;
            }
        }
    }
    lds_barrier();

    if (wave == 0u) {
        uint32_t rk[16];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const r4d_u32x4 v = *(const r4d_u32x4*)(&sl.work.m1.rk[c * 128 + (int)lane * 4]);
            rk[c * 4 + 0] = v[0];
            rk[c * 4 + 1] = v[1];
            rk[c * 4 + 2] = v[2];
            rk[c * 4 + 3] = v[3];
        }
        const int mine_e = r4d_router_topk_from_rk<16>(rk, sl.work.m1.cand_rk, sl.work.m1.cand_e, k,
                                                       (int)lane);
        const float chosen = ((int)lane < k) ? sl.work.m1.p[mine_e] : 0.0f;
        const float total  = r4d_router_total(chosen, k, score);
        const float mult   = norm ? factor / (total + 1e-20f) : factor;
        if ((int)lane < k) {
            ids[lane] = mine_e;
            weights[lane] = chosen * mult;
        }
        if (gate && lane == 0u) gate[0] = 0x3f80u;

        const int e_loc = mine_e - base;
        const int32_t my_pe = ((int)lane < k && e_loc >= 0 && e_loc < n_local)
                                  ? sort_place(e_loc, (uint32_t)n_local, prot)
                                  : -1;
        const uint32_t active_mask = __builtin_amdgcn_ballot_w32(my_pe >= 0);
        const int32_t carry = __builtin_popcount(active_mask);
        uint32_t skey = (my_pe >= 0) ? (uint32_t)my_pe : 0xFFFFFFFFu;
        uint32_t sslot = lane;
        r4d_bitonic_sort_pair_32_asc(skey, sslot, (int)lane);
        if ((int)lane < carry) {
            sorted[lane] = (int32_t)sslot;
            if constexpr (INV) inv[sslot] = (int32_t)lane;
            sl.work.m1.pe[lane] = (int32_t)skey;
        } else if ((int)lane < k) {
            sorted[lane] = -1;
        }
        if constexpr (INV) {
            if ((int)lane < k && my_pe < 0) inv[lane] = -1;
        }
        if (lane == 0u) {
            off[n_local] = carry;
            sl.work.m1.carry = carry;
        }
    }
    lds_barrier();

    const int32_t carry = sl.work.m1.carry;
    for (uint32_t e = tid; e < (uint32_t)n_local; e += kStride) {
        int32_t o = 0, c = 0;
        for (int32_t q = 0; q < carry; ++q) {
            const int32_t pe_q = sl.work.m1.pe[q];
            o += (pe_q < (int32_t)e) ? 1 : 0;
            c += (pe_q == (int32_t)e) ? 1 : 0;
        }
        off[e] = o;
        cnt[e] = c;
    }
}

template <int OWN, uint32_t NW, bool INV, bool MULTI = (NW == 32u), bool ONLY_MULTI = false,
          bool USE_BITONIC = false>
__device__ __forceinline__ void r4d_router_sigmoid_scatter_body(
    RouterScatterLds<NW, MULTI>& sl, const float* logits, int* __restrict__ ids,
    float* __restrict__ weights, int32_t* __restrict__ sorted, int32_t* __restrict__ off,
    int32_t* __restrict__ cnt, uint16_t* __restrict__ gate, int32_t* __restrict__ inv,
    long lp, long ip, long wp, long gp, int m, int ne, int n_local, int k, int norm, float factor,
    int base, Protect prot, uint32_t tid, uint32_t lane, uint32_t wave, int logit_bias = 0, int score = 0) {
    static_assert(!USE_BITONIC || !MULTI, "bitonic scatter uses per-wave candidate scratch (!MULTI)");
    const bool single = (!ONLY_MULTI) && ((!MULTI) || (m <= (int)NW));
    [[maybe_unused]] int32_t my_pe = -1;
    [[maybe_unused]] int32_t my_tk = 0;
    if constexpr (!ONLY_MULTI) {
        if (single) {
            if ((int)wave < m) {
                int sel;
                if constexpr (USE_BITONIC) {
                    sel = r4d_router_sigmoid_row_bitonic<OWN>(
                        logits, sl.bias, sl.work.gen.u.cand.rk[wave], sl.work.gen.u.cand.e[wave],
                        ids, weights, lp, ip, wp, (int)wave, ne, k, norm, factor, (int)lane,
                        logit_bias, score);
                } else {
                    sel = r4d_router_sigmoid_row_lds<OWN>(
                        logits, sl.bias, ids, weights, lp, ip, wp, (int)wave, ne, k, norm, factor,
                        (int)lane, logit_bias, score);
                }
                const int e = sel - base;
                if ((int)lane < k) {
                    my_pe = (e >= 0 && e < n_local) ? sort_place(e, (uint32_t)n_local, prot) : -1;
                    if (my_pe >= 0) my_tk = atomicAdd(&sl.cnt[my_pe], 1);
                }
                if (gate && lane == 0u) gate[(long)wave * gp] = 0x3f80u;
            }
        }
    }
    if constexpr (MULTI) {
        if (ONLY_MULTI || !single) {
            for (int r = (int)wave; r < m; r += (int)NW) {
                const int e = r4d_router_sigmoid_row_lds<OWN>(
                    logits, sl.bias, ids, weights, lp, ip, wp, r, ne, k, norm, factor, (int)lane,
                    logit_bias, score) -
                    base;
                if ((int)lane < k) {
                    const int32_t pe =
                        (e >= 0 && e < n_local) ? sort_place(e, (uint32_t)n_local, prot) : -1;
                    const int slot = r * k + (int)lane;
                    sl.work.gen.e[slot] = pe;
                    if (pe >= 0) sl.work.gen.tk[slot] = atomicAdd(&sl.cnt[pe], 1);
                }
                if (gate && lane == 0u) gate[(long)r * gp] = 0x3f80u;
            }
        }
    }
    lds_barrier();

    int32_t carry = 0;
    int32_t any_multi = 0;
    for (uint32_t b0 = 0, t = 0; b0 < (uint32_t)n_local; b0 += NW * 32u, ++t) {
        const uint32_t e = b0 + tid;
        const int32_t v = (e < (uint32_t)n_local) ? sl.cnt[e] : 0;
        if (v > 1) any_multi = 1;
        const int32_t x = wave_incl_scan_i32(v, lane);
        if (lane == 31u) sl.wt[t][wave] = x;
        lds_barrier();
        const int32_t wv = (lane < NW) ? sl.wt[t][lane] : 0;
        const int32_t ws = wave_incl_scan_i32(wv, lane);
        const int32_t tot = __builtin_amdgcn_readlane(ws, (int)NW - 1);
        const int32_t below =
            wave ? __builtin_amdgcn_readlane(ws, __builtin_amdgcn_readfirstlane((int)wave - 1)) : 0;
        if (e < (uint32_t)n_local) {
            const int32_t o = carry + below + x - v;
            sl.off[e] = o;
            off[e] = o;
            cnt[e] = v;
        }
        carry += tot;
    }
    if (tid == 0u) off[n_local] = carry;
    if (__builtin_amdgcn_ballot_w32(any_multi != 0) && lane == 0u) atomicOr(&sl.multi, 1u);
    lds_barrier();

    const uint32_t T = (uint32_t)(m * k);
    for (uint32_t i = (uint32_t)carry + tid; i < T; i += NW * 32u) sorted[i] = -1;

    const uint32_t multi = sl.multi;
    if constexpr (!ONLY_MULTI) {
        if (single) {
            const bool active = (int)wave < m && (int)lane < k;
            const int32_t slot = (int32_t)((int)wave * k + (int)lane);
            if (multi == 0u) {
                if (active) {
                    if (my_pe >= 0) {
                        const int32_t o = sl.off[my_pe];
                        sorted[o] = slot;
                        if constexpr (INV) inv[slot] = o;
                    } else if constexpr (INV) {
                        inv[slot] = -1;
                    }
                }
            } else {
                if (active && my_pe >= 0 && sl.cnt[my_pe] > 1)
                    sl.work.gen.u.run[sl.off[my_pe] + my_tk] = slot;
                lds_barrier();
                if (active) {
                    if (my_pe < 0) {
                        if constexpr (INV) inv[slot] = -1;
                    } else {
                        const int32_t o = sl.off[my_pe], n = sl.cnt[my_pe];
                        int32_t rank = 0;
                        if (n > 1) {
                            for (int32_t q = 0; q < n; ++q) rank += sl.work.gen.u.run[o + q] < slot;
                        }
                        sorted[o + rank] = slot;
                        if constexpr (INV) inv[slot] = o + rank;
                    }
                }
            }
        }
    }
    if constexpr (MULTI) {
        if (ONLY_MULTI || !single) {
            if (multi == 0u) {
                for (uint32_t i = tid; i < T; i += NW * 32u) {
                    const int32_t pe = sl.work.gen.e[i];
                    if (pe >= 0) {
                        const int32_t o = sl.off[pe];
                        sorted[o] = (int32_t)i;
                        if constexpr (INV) inv[i] = o;
                    } else if constexpr (INV) {
                        inv[i] = -1;
                    }
                }
            } else {
                for (uint32_t i = tid; i < T; i += NW * 32u) {
                    const int32_t pe = sl.work.gen.e[i];
                    if (pe >= 0 && sl.cnt[pe] > 1)
                        sl.work.gen.u.run[sl.off[pe] + sl.work.gen.tk[i]] = (int32_t)i;
                }
                lds_barrier();
                for (uint32_t i = tid; i < T; i += NW * 32u) {
                    const int32_t pe = sl.work.gen.e[i];
                    if (pe < 0) {
                        if constexpr (INV) inv[i] = -1;
                        continue;
                    }
                    const int32_t o = sl.off[pe], n = sl.cnt[pe];
                    int32_t rank = 0;
                    if (n > 1) {
                        for (int32_t q = 0; q < n; ++q) rank += sl.work.gen.u.run[o + q] < (int32_t)i;
                    }
                    sorted[o + rank] = (int32_t)i;
                    if constexpr (INV) inv[i] = o + rank;
                }
            }
        }
    }
}

template <int OWN, uint32_t NW, bool INV, class CH = R4dUnchained>
__global__ void __launch_bounds__(NW * 32) router_sigmoid_scatter_kernel(
    const float* __restrict__ logits, const float* __restrict__ bias, int* __restrict__ ids,
    float* __restrict__ weights, int32_t* __restrict__ sorted, int32_t* __restrict__ off,
    int32_t* __restrict__ cnt, uint16_t* __restrict__ gate, int32_t* __restrict__ inv,
    long lp, long bp, long ip, long wp, long gp, int m, int ne, int n_local, int k, int norm,
    float factor, int base, Protect prot, int logit_bias, int score = 0) {
    __shared__ RouterScatterLds<NW> sl;
    const uint32_t tid = threadIdx.x, lane = tid & 31u, wave = tid >> 5;
    if constexpr (NW == 8u) {
        if (m == 1) {
            const uint32_t e0 = tid, e1 = tid + 256u;
            float bv0 = 0.0f, bv1 = 0.0f;
            if (bp == 1) {
                if (e0 < (uint32_t)ne) bv0 = bias[e0];
                if (e1 < (uint32_t)ne) bv1 = bias[e1];
            } else {
                if (e0 < (uint32_t)ne) bv0 = bias[(long)e0 * bp];
                if (e1 < (uint32_t)ne) bv1 = bias[(long)e1 * bp];
            }
            if (CH::on) r4d_chain_wait_vec();
            r4d_router_sigmoid_scatter_m1<NW, INV, false, false, true>(
                sl, logits, bias, ids, weights, sorted, off, cnt, gate, inv, bp, ne, n_local, k,
                norm, factor, base, prot, tid, lane, wave, logit_bias, bv0, bv1, score);
            if (CH::on) r4d_chain_done();
            return;
        }
    }
    for (uint32_t e = tid; e < (uint32_t)n_local; e += NW * 32u) sl.cnt[e] = 0;
    if (tid == 0u) sl.multi = 0u;
    r4d_router_stage_bias<NW, false>(sl.bias, bias, bp, ne, tid);
    lds_barrier();
    if (CH::on) r4d_chain_wait_vec();
    r4d_router_sigmoid_scatter_body<OWN, NW, INV>(sl, logits, ids, weights, sorted, off, cnt, gate,
                                                  inv, lp, ip, wp, gp, m, ne, n_local, k, norm,
                                                  factor, base, prot, tid, lane, wave, logit_bias, score);
    if (CH::on) r4d_chain_done();
}

/* ---- Fused BF16 router GEMM (F32 logits) + sigmoid top-k + stable counting sort ----
 *
 * Two GEMM forms share the instance arrival counter and single-workgroup RouterRankTree top-k +
 * stable counting sort:
 *   1. Skinny decode (`M <= 8`, `K >= 256`, `K % 256 == 0`): K-contiguous coalesced BF16 GEMV
 *      (`router_sigmoid_gemv_scatter_kernel`). Each 8-wave workgroup covers 16 expert rows (2
 *      rows/wave, SK = 1) so 512 experts span 32 workgroups (1 per WGP, 256 waves <= chain_room).
 *      BM=1 double-buffers 2 K-chunks (4 weight loads = 2 KiB/wave in flight) and uses the
 *      parallel 2-barrier M=1 scatter; BM=4/8 reuse cached activations across 2 expert rows with
 *      coalesced global loads (avoiding non-temporal loads on gfx1201) and split-half A prefetch
 *      at BM=8 to stay within <= 96 VGPRs.
 *   2. Multi-row (`M = 9..64`) and small/unaligned-K fallback (`router_sigmoid_gemm_scatter_kernel`):
 *      every 16-wave workgroup owns one 16-column weight tile (`grid.x = ceil(n_expert / 16) <= 32`)
 *      and reuses each weight fragment across all `MB = ceil(M / 16)` 16-row activation tiles via
 *      gfx12 wave32 BF16 WMMA, reducing split-K partials in <= 32 KiB LDS before arrival. */
constexpr long long kRsgMaxM = 64;

#if defined(RAD_HIP_STRICT_BUILTINS)   // r4d_dt16.h
typedef short   rsg_v8bf __attribute__((ext_vector_type(8)));
#else
typedef __bf16 rsg_v8bf __attribute__((ext_vector_type(8)));
#endif
typedef float  rsg_v8f  __attribute__((ext_vector_type(8)));
typedef __attribute__((address_space(1))) const r4d_u32x4* rsg_gu4;

__device__ __forceinline__ rsg_v8f rsg_mma(rsg_v8bf a, rsg_v8bf b, rsg_v8f c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}

__device__ __forceinline__ r4d_u32x4 rsg_load128(const uint8_t* base, uint32_t off, int u) {
    return *(rsg_gu4)(const void*)(base + (size_t)u * 32u + off);
}

__device__ __forceinline__ r4d_u32x4 rsg_load128_g(const uint8_t* base, uint32_t off) {
    return *(rsg_gu4)(const void*)(base + off);
}

/* Low-to-high DPP wave sums matching red16's reduction order (xor 1, 2, 4, 8, 16) so BM = 1, 4,
 * and 8 produce bit-identical logits per token row across M = 1..8. */
__device__ __forceinline__ float rsg_wave_sum_lo(float v) {
    v = r4d_dpp_xor_add<0x161>(v);
    v = r4d_dpp_xor_add<0x162>(v);
    v = r4d_dpp_xor_add<0x164>(v);
    v = r4d_dpp_xor_add<0x168>(v);
    return v + swap16(v);
}

__device__ __forceinline__ float rsg_red8(float (&a)[8], uint32_t lane) {
    const bool l1 = (lane & 1u) != 0u, l2 = (lane & 2u) != 0u, l4 = (lane & 4u) != 0u;
    float b[4], c[2];
#pragma unroll
    for (uint32_t q = 0; q < 8; ++q) a[q] = r4d_dpp_xor_add<0x161>(a[q]);
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) b[j] = r4d_dpp_xor_add<0x162>(r4d_pick(l1, a[4 + j], a[j]));
#pragma unroll
    for (uint32_t j = 0; j < 2; ++j) c[j] = r4d_dpp_xor_add<0x164>(r4d_pick(l2, b[2 + j], b[j]));
    const float v = r4d_dpp_xor_add<0x168>(r4d_pick(l4, c[1], c[0]));
    return v + swap16(v);
}

__device__ __forceinline__ uint32_t rsg_red8_row(uint32_t lane) {
    return ((lane & 1u) << 2) | (lane & 2u) | ((lane & 4u) >> 2);
}

/* Permute contiguous 8-BF16 half-rows (lanes 0..15 hold k+0..7, lanes 16..31 hold k+8..15) into
 * the gfx12 wave32 BF16 WMMA operand layout (lanes 0..15: k+0..3, k+8..11; lanes 16..31:
 * k+4..7, k+12..15) by swapping the inner 8 bytes across lane ^ 16. All 32 lanes must be active. */
__device__ __forceinline__ rsg_v8bf rsg_unpack_frag(r4d_u32x4 v, bool hi) {
    const uint32_t v0 = v[0], v1 = v[1], v2 = v[2], v3 = v[3];
    const uint32_t send0 = hi ? v0 : v2;
    const uint32_t send1 = hi ? v1 : v3;
    const uint32_t recv0 = r4d_xor_lane_u32<16>(send0);
    const uint32_t recv1 = r4d_xor_lane_u32<16>(send1);
    const r4d_u32x4 out = {
        hi ? recv0 : v0,
        hi ? recv1 : v1,
        hi ? v2    : recv0,
        hi ? v3    : recv1,
    };
    return __builtin_bit_cast(rsg_v8bf, out);
}

template <int MB>
__device__ __forceinline__ void rsg_item(const uint16_t* __restrict__ A,
                                         const uint16_t* __restrict__ W, int M, int K, int N,
                                         int n0, int ks, int SK, int lane, rsg_v8f (&acc)[MB],
                                         r4d_u32x4 bw_pre) {
    if (n0 >= N) return;
    const int Ks = K / SK, ksteps = Ks / 16, kbase = ks * Ks;
    const bool hi = (lane & 16) != 0;
    const int lr = lane & 15;
    const uint32_t kh_el = 8u * (uint32_t)(lane >> 4);
    const int wr_lim = (N - 1) - n0;
    const int wr = lr < wr_lim ? lr : wr_lim;
    const uint32_t woff = ((uint32_t)wr * (uint32_t)K + kh_el) * 2u;
    const uint32_t aoff_full = ((uint32_t)lr * (uint32_t)K + kh_el) * 2u;
    const int ar_lim = (M - 1) - (MB - 1) * 16;
    const int ar_last = lr < ar_lim ? lr : ar_lim;
    const uint32_t aoff_last = ((uint32_t)ar_last * (uint32_t)K + kh_el) * 2u;
    const uint8_t* wbase = (const uint8_t*)(W + (size_t)n0 * (size_t)K + (size_t)kbase);
    const uint8_t* abase[MB];
#pragma unroll
    for (int i = 0; i < MB; ++i)
        abase[i] = (const uint8_t*)(A + (size_t)(i * 16) * (size_t)K + (size_t)kbase);
    auto aoff_of = [&](int i) -> uint32_t { return (i == MB - 1) ? aoff_last : aoff_full; };

    /* Software-pipelined ping-pong double buffering with interleaved W/A loads per K-step so
     * FIFO loadcnt waits release each step as soon as its pair returns without draining the
     * prefetched next stage, and alternating buffer slots avoid per-step register copies. */
    if constexpr (MB == 1) {
        const uint32_t aoff0 = aoff_of(0);
        int s = 0;
        if (ksteps >= 4) {
            r4d_u32x4 bw[2][4], aw[2][4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                bw[0][u] = (u == 0) ? bw_pre : rsg_load128(wbase, woff, u);
                aw[0][u] = rsg_load128(abase[0], aoff0, u);
            }
            wbase += 128u;
            abase[0] += 128u;
            s = 4;
            for (; s + 8 <= ksteps; s += 8) {
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    bw[1][u] = rsg_load128(wbase, woff, u);
                    aw[1][u] = rsg_load128(abase[0], aoff0, u);
                }
                sched_barrier();
#pragma unroll
                for (int u = 0; u < 4; ++u)
                    acc[0] = rsg_mma(rsg_unpack_frag(aw[0][u], hi),
                                     rsg_unpack_frag(bw[0][u], hi), acc[0]);
                sched_barrier();
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    bw[0][u] = rsg_load128(wbase, woff, 4 + u);
                    aw[0][u] = rsg_load128(abase[0], aoff0, 4 + u);
                }
                wbase += 256u;
                abase[0] += 256u;
                sched_barrier();
#pragma unroll
                for (int u = 0; u < 4; ++u)
                    acc[0] = rsg_mma(rsg_unpack_frag(aw[1][u], hi),
                                     rsg_unpack_frag(bw[1][u], hi), acc[0]);
                sched_barrier();
            }
            if (s + 4 <= ksteps) {
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    bw[1][u] = rsg_load128(wbase, woff, u);
                    aw[1][u] = rsg_load128(abase[0], aoff0, u);
                }
                wbase += 128u;
                abase[0] += 128u;
                s += 4;
                sched_barrier();
#pragma unroll
                for (int u = 0; u < 4; ++u)
                    acc[0] = rsg_mma(rsg_unpack_frag(aw[0][u], hi),
                                     rsg_unpack_frag(bw[0][u], hi), acc[0]);
                sched_barrier();
#pragma unroll
                for (int u = 0; u < 4; ++u)
                    acc[0] = rsg_mma(rsg_unpack_frag(aw[1][u], hi),
                                     rsg_unpack_frag(bw[1][u], hi), acc[0]);
            } else {
#pragma unroll
                for (int u = 0; u < 4; ++u)
                    acc[0] = rsg_mma(rsg_unpack_frag(aw[0][u], hi),
                                     rsg_unpack_frag(bw[0][u], hi), acc[0]);
            }
        }
        for (; s < ksteps; ++s) {
            const r4d_u32x4 b = (s == 0) ? bw_pre : rsg_load128(wbase, woff, 0);
            const r4d_u32x4 a = rsg_load128(abase[0], aoff0, 0);
            wbase += 32u;
            abase[0] += 32u;
            acc[0] = rsg_mma(rsg_unpack_frag(a, hi), rsg_unpack_frag(b, hi), acc[0]);
        }
    } else if constexpr (MB == 2) {
        const uint32_t aoff0 = aoff_of(0), aoff1 = aoff_of(1);
        int s = 0;
        if (ksteps >= 2) {
            r4d_u32x4 bw[2][2], aw[2][2][2];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                bw[0][u] = (u == 0) ? bw_pre : rsg_load128(wbase, woff, u);
                aw[0][u][0] = rsg_load128(abase[0], aoff0, u);
                aw[0][u][1] = rsg_load128(abase[1], aoff1, u);
            }
            wbase += 64u;
            abase[0] += 64u;
            abase[1] += 64u;
            s = 2;
            for (; s + 4 <= ksteps; s += 4) {
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    bw[1][u] = rsg_load128(wbase, woff, u);
                    aw[1][u][0] = rsg_load128(abase[0], aoff0, u);
                    aw[1][u][1] = rsg_load128(abase[1], aoff1, u);
                }
                sched_barrier();
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const rsg_v8bf bf = rsg_unpack_frag(bw[0][u], hi);
                    acc[0] = rsg_mma(rsg_unpack_frag(aw[0][u][0], hi), bf, acc[0]);
                    acc[1] = rsg_mma(rsg_unpack_frag(aw[0][u][1], hi), bf, acc[1]);
                }
                sched_barrier();
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    bw[0][u] = rsg_load128(wbase, woff, 2 + u);
                    aw[0][u][0] = rsg_load128(abase[0], aoff0, 2 + u);
                    aw[0][u][1] = rsg_load128(abase[1], aoff1, 2 + u);
                }
                wbase += 128u;
                abase[0] += 128u;
                abase[1] += 128u;
                sched_barrier();
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const rsg_v8bf bf = rsg_unpack_frag(bw[1][u], hi);
                    acc[0] = rsg_mma(rsg_unpack_frag(aw[1][u][0], hi), bf, acc[0]);
                    acc[1] = rsg_mma(rsg_unpack_frag(aw[1][u][1], hi), bf, acc[1]);
                }
                sched_barrier();
            }
            if (s + 2 <= ksteps) {
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    bw[1][u] = rsg_load128(wbase, woff, u);
                    aw[1][u][0] = rsg_load128(abase[0], aoff0, u);
                    aw[1][u][1] = rsg_load128(abase[1], aoff1, u);
                }
                wbase += 64u;
                abase[0] += 64u;
                abase[1] += 64u;
                s += 2;
                sched_barrier();
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const rsg_v8bf bf = rsg_unpack_frag(bw[0][u], hi);
                    acc[0] = rsg_mma(rsg_unpack_frag(aw[0][u][0], hi), bf, acc[0]);
                    acc[1] = rsg_mma(rsg_unpack_frag(aw[0][u][1], hi), bf, acc[1]);
                }
                sched_barrier();
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const rsg_v8bf bf = rsg_unpack_frag(bw[1][u], hi);
                    acc[0] = rsg_mma(rsg_unpack_frag(aw[1][u][0], hi), bf, acc[0]);
                    acc[1] = rsg_mma(rsg_unpack_frag(aw[1][u][1], hi), bf, acc[1]);
                }
            } else {
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const rsg_v8bf bf = rsg_unpack_frag(bw[0][u], hi);
                    acc[0] = rsg_mma(rsg_unpack_frag(aw[0][u][0], hi), bf, acc[0]);
                    acc[1] = rsg_mma(rsg_unpack_frag(aw[0][u][1], hi), bf, acc[1]);
                }
            }
        }
        for (; s < ksteps; ++s) {
            const r4d_u32x4 b = (s == 0) ? bw_pre : rsg_load128(wbase, woff, 0);
            const r4d_u32x4 a0 = rsg_load128(abase[0], aoff0, 0);
            const r4d_u32x4 a1 = rsg_load128(abase[1], aoff1, 0);
            wbase += 32u;
            abase[0] += 32u;
            abase[1] += 32u;
            const rsg_v8bf bf = rsg_unpack_frag(b, hi);
            acc[0] = rsg_mma(rsg_unpack_frag(a0, hi), bf, acc[0]);
            acc[1] = rsg_mma(rsg_unpack_frag(a1, hi), bf, acc[1]);
        }
    } else {
        if (ksteps >= 1) {
            r4d_u32x4 bw[2], aw[2][MB];
            bw[0] = bw_pre;
#pragma unroll
            for (int i = 0; i < MB; ++i) aw[0][i] = rsg_load128(abase[i], aoff_of(i), 0);
            wbase += 32u;
#pragma unroll
            for (int i = 0; i < MB; ++i) abase[i] += 32u;
            auto step_pair = [&](int u0) {
                bw[1] = rsg_load128(wbase, woff, u0);
#pragma unroll
                for (int i = 0; i < MB; ++i) aw[1][i] = rsg_load128(abase[i], aoff_of(i), u0);
                sched_barrier();
                {
                    const rsg_v8bf bf = rsg_unpack_frag(bw[0], hi);
#pragma unroll
                    for (int i = 0; i < MB; ++i)
                        acc[i] = rsg_mma(rsg_unpack_frag(aw[0][i], hi), bf, acc[i]);
                }
                sched_barrier();
                bw[0] = rsg_load128(wbase, woff, u0 + 1);
#pragma unroll
                for (int i = 0; i < MB; ++i) aw[0][i] = rsg_load128(abase[i], aoff_of(i), u0 + 1);
                sched_barrier();
                {
                    const rsg_v8bf bf = rsg_unpack_frag(bw[1], hi);
#pragma unroll
                    for (int i = 0; i < MB; ++i)
                        acc[i] = rsg_mma(rsg_unpack_frag(aw[1][i], hi), bf, acc[i]);
                }
                sched_barrier();
            };
            int s = 1;
            for (; s + 4 <= ksteps; s += 4) {
                step_pair(0);
                step_pair(2);
                wbase += 128u;
#pragma unroll
                for (int i = 0; i < MB; ++i) abase[i] += 128u;
            }
            for (; s + 2 <= ksteps; s += 2) {
                step_pair(0);
                wbase += 64u;
#pragma unroll
                for (int i = 0; i < MB; ++i) abase[i] += 64u;
            }
            if (s < ksteps) {
                bw[1] = rsg_load128(wbase, woff, 0);
#pragma unroll
                for (int i = 0; i < MB; ++i) aw[1][i] = rsg_load128(abase[i], aoff_of(i), 0);
                sched_barrier();
                {
                    const rsg_v8bf bf = rsg_unpack_frag(bw[0], hi);
#pragma unroll
                    for (int i = 0; i < MB; ++i)
                        acc[i] = rsg_mma(rsg_unpack_frag(aw[0][i], hi), bf, acc[i]);
                }
                sched_barrier();
                {
                    const rsg_v8bf bf = rsg_unpack_frag(bw[1], hi);
#pragma unroll
                    for (int i = 0; i < MB; ++i)
                        acc[i] = rsg_mma(rsg_unpack_frag(aw[1][i], hi), bf, acc[i]);
                }
            } else {
                const rsg_v8bf bf = rsg_unpack_frag(bw[0], hi);
#pragma unroll
                for (int i = 0; i < MB; ++i)
                    acc[i] = rsg_mma(rsg_unpack_frag(aw[0][i], hi), bf, acc[i]);
            }
        }
    }
}

template <int M0T, int NMT, int MB, uint32_t NW>
__device__ __forceinline__ void rsg_reduce_phase(
    float* __restrict__ red, const rsg_v8f (&acc)[MB], float* lg, long lp, int M, int N, int n0,
    int SK, uint32_t tid, uint32_t wave, uint32_t lane) {
    if (wave < (uint32_t)SK) {
#pragma unroll
        for (int pm = 0; pm < NMT; ++pm) {
            float* const slot = red + ((size_t)pm * (size_t)SK + (size_t)wave) * 256u;
#pragma unroll
            for (int e = 0; e < 8; ++e) slot[e * 32 + (int)lane] = acc[M0T + pm][e];
        }
    }
    lds_barrier();
    for (uint32_t idx = tid; idx < (uint32_t)(NMT * 256); idx += NW * 32u) {
        const uint32_t pm = idx >> 8, o = idx & 255u;
        float v = 0.f;
        for (int s = 0; s < SK; ++s)
            v += red[((size_t)pm * (size_t)SK + (size_t)s) * 256u + o];
        const uint32_t l = o & 31u;
        const int n = n0 + (int)(l & 15u);
        const int m = (M0T + (int)pm) * 16 + (int)(8u * (l >> 4) + (o >> 5));
        if (n < N && m < M) lg[(size_t)m * (size_t)lp + (size_t)n] = v;
    }
}

struct RsgGeom {
    uint32_t M, K, n_expert, n_local, top_k;
    int32_t  norm, base, logit_bias, score;
    float    factor;
    uint32_t sk;
};

/* Cross-workgroup arrival release, self-resetting counter update, and last-block acquire +
 * RouterRankTree top-k + stable counting sort in the reused dynamic LDS buffer. Non-last
 * blocks pay only an agent-scope release and local barriers (no global_inv). */
template <int OWN, uint32_t NW, bool INV, bool MULTI, bool IS_M1 = false, bool USE_BITONIC = false>
__device__ __forceinline__ void rsg_arrive_and_scatter(
    unsigned char* __restrict__ rsg_smem, const float* __restrict__ bias, float* lg,
    int* __restrict__ ids, float* __restrict__ weights, int32_t* __restrict__ sorted,
    int32_t* __restrict__ off, int32_t* __restrict__ cnt, int32_t* __restrict__ inv,
    unsigned int* __restrict__ ctr, long lp, long bp, long ip, long wp, RsgGeom g, Protect prot,
    uint32_t tid, uint32_t wave, uint32_t lane) {
    using Rsl = RouterScatterLds<NW, MULTI>;
    static_assert(offsetof(Rsl, off) >= offsetof(Rsl, work) + sizeof(Rsl::work),
                  "s_last must not overlap RouterScatterLds::work");
    static_assert(offsetof(Rsl, off) >= offsetof(Rsl, cnt) + sizeof(Rsl::cnt),
                  "s_last must not overlap RouterScatterLds::cnt");
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    lds_barrier();
    unsigned int* const s_last =
        reinterpret_cast<unsigned int*>(&reinterpret_cast<Rsl*>(rsg_smem)->off[0]);
    if (tid == 0u) {
        const unsigned int prev =
            __hip_atomic_fetch_add(ctr, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        const unsigned int is_last = (prev + 1u == gridDim.x) ? 1u : 0u;
        if (is_last) __hip_atomic_store(ctr, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        *s_last = is_last;
    }
    lds_barrier();
    const bool last = (*s_last != 0u);
    if (last) {
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        RouterScatterLds<NW, MULTI>& sl = *reinterpret_cast<RouterScatterLds<NW, MULTI>*>(rsg_smem);
        if constexpr (IS_M1) {
            r4d_router_sigmoid_scatter_m1<NW, INV, MULTI, true>(
                sl, lg, bias, ids, weights, sorted, off, cnt, (uint16_t*)nullptr, inv, bp,
                (int)g.n_expert, (int)g.n_local, (int)g.top_k, g.norm, g.factor, g.base, prot, tid,
                lane, wave, g.logit_bias, 0.0f, 0.0f, g.score);
        } else {
            if constexpr (!MULTI) {
                if (g.M == 1u) {
                    r4d_router_sigmoid_scatter_m1<NW, INV, MULTI, true>(
                        sl, lg, bias, ids, weights, sorted, off, cnt, (uint16_t*)nullptr, inv, bp,
                        (int)g.n_expert, (int)g.n_local, (int)g.top_k, g.norm, g.factor, g.base,
                        prot, tid, lane, wave, g.logit_bias, 0.0f, 0.0f, g.score);
                    return;
                }
            }
            for (uint32_t e = tid; e < g.n_local; e += NW * 32u) sl.cnt[e] = 0;
            if (tid == 0u) sl.multi = 0u;
            r4d_router_stage_bias<NW, true>(sl.bias, bias, bp, (int)g.n_expert, tid);
            lds_barrier();

            r4d_router_sigmoid_scatter_body<OWN, NW, INV, MULTI, MULTI, USE_BITONIC>(
                sl, lg, ids, weights, sorted, off, cnt, (uint16_t*)nullptr, inv, lp, ip, wp, 0,
                (int)g.M, (int)g.n_expert, (int)g.n_local, (int)g.top_k, g.norm, g.factor, g.base,
                prot, tid, lane, wave, g.logit_bias, g.score);
        }
    }
}

/* Skinny-M (`M <= 8`, `K >= 256`, `K % 256 == 0`) K-contiguous coalesced BF16 GEMV + top-k +
 * scatter. Each 8-wave workgroup covers 16 expert rows (2 rows/wave, SK = 1) so 512 experts span
 * 32 workgroups (1 per WGP, 256 waves total <= chain_room) with zero LDS combine and zero extra
 * barrier before release. BM=1 double-buffers 2 K-chunks (4 weight loads = 2 KiB/wave in flight)
 * and executes the 2-barrier parallel M=1 scatter; BM=4/8 reuse cached activations with split-half
 * A prefetch at BM=8 to stay <= 96 VGPRs. */
template <int OWN, int BM, bool INV, class CH = R4dUnchained>
__global__ __launch_bounds__(8 * 32) R4D_WAVES(8) void router_sigmoid_gemv_scatter_kernel(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ W,
    const float* __restrict__ bias, float* lg, int* __restrict__ ids,
    float* __restrict__ weights, int32_t* __restrict__ sorted, int32_t* __restrict__ off,
    int32_t* __restrict__ cnt, int32_t* __restrict__ inv, unsigned int* __restrict__ ctr,
    long lp, long bp, long ip, long wp, RsgGeom g, Protect prot) {
    static_assert(BM == 1 || BM == 4 || BM == 8, "supported GEMV row tiles");
    constexpr uint32_t kNW = 8u;
    constexpr size_t kStepBytes = 256u * sizeof(uint16_t);
    extern __shared__ __align__(16) unsigned char rsg_smem[];
    const uint32_t tid = threadIdx.x, lane = tid & 31u;
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(tid >> 5));

    const int M = (int)g.M;
    const int K = (int)g.K;
    const int N = (int)g.n_expert;
    const uint32_t r0 = blockIdx.x * 16u + wave * 2u;
    const int iters = K >> 8;
    const uint32_t r1 = (r0 + 1u < (uint32_t)N) ? (r0 + 1u) : r0;
    const uint32_t lane_off = lane * 16u;
    const uint8_t* pw0 = (const uint8_t*)(W + (size_t)r0 * (size_t)K);
    const uint8_t* pw1 = (const uint8_t*)(W + (size_t)r1 * (size_t)K);
    r4d_u32x4 w0_pre = { 0u, 0u, 0u, 0u };
    r4d_u32x4 w1_pre = { 0u, 0u, 0u, 0u };
    if (r0 < (uint32_t)N && iters > 0) {
        w0_pre = rsg_load128_g(pw0, lane_off);
        w1_pre = rsg_load128_g(pw1, lane_off);
    }
    if (CH::on) r4d_chain_wait_vec();

    float acc[2][BM];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int m = 0; m < BM; ++m) acc[r][m] = 0.0f;

    if (r0 < (uint32_t)N && iters > 0) {
        if constexpr (BM == 1) {
            const uint8_t* pa0 = (const uint8_t*)A;
            auto fma1 = [&](r4d_u32x4 w0, r4d_u32x4 w1, r4d_u32x4 a) {
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float a0 = bf16w_lo(a[p]);
                    const float a1 = bf16w_hi(a[p]);
                    acc[0][0] = __builtin_fmaf(a0, bf16w_lo(w0[p]), acc[0][0]);
                    acc[1][0] = __builtin_fmaf(a0, bf16w_lo(w1[p]), acc[1][0]);
                    acc[0][0] = __builtin_fmaf(a1, bf16w_hi(w0[p]), acc[0][0]);
                    acc[1][0] = __builtin_fmaf(a1, bf16w_hi(w1[p]), acc[1][0]);
                }
            };
            auto load_w2 = [&](r4d_u32x4 (&wb)[4]) {
                wb[0] = rsg_load128_g(pw0, lane_off);
                wb[1] = rsg_load128_g(pw1, lane_off);
                wb[2] = rsg_load128_g(pw0 + kStepBytes, lane_off);
                wb[3] = rsg_load128_g(pw1 + kStepBytes, lane_off);
            };
            auto load_a2 = [&](r4d_u32x4 (&ab)[2]) {
                ab[0] = rsg_load128_g(pa0, lane_off);
                ab[1] = rsg_load128_g(pa0 + kStepBytes, lane_off);
            };
            auto advance2 = [&]() {
                pw0 += 2u * kStepBytes;
                pw1 += 2u * kStepBytes;
                pa0 += 2u * kStepBytes;
            };
            auto fma2 = [&](const r4d_u32x4 (&wb)[4], const r4d_u32x4 (&ab)[2]) {
                fma1(wb[0], wb[1], ab[0]);
                fma1(wb[2], wb[3], ab[1]);
            };

            if (iters >= 2) {
                r4d_u32x4 wbuf[2][4];
                r4d_u32x4 abuf[2][2];
                wbuf[0][0] = w0_pre;
                wbuf[0][1] = w1_pre;
                wbuf[0][2] = rsg_load128_g(pw0 + kStepBytes, lane_off);
                wbuf[0][3] = rsg_load128_g(pw1 + kStepBytes, lane_off);
                load_a2(abuf[0]);
                int t = 2;
                for (; t + 3 < iters; t += 4) {
                    advance2();
                    load_w2(wbuf[1]);
                    load_a2(abuf[1]);
                    sched_barrier();
                    fma2(wbuf[0], abuf[0]);
                    sched_barrier();

                    advance2();
                    load_w2(wbuf[0]);
                    load_a2(abuf[0]);
                    sched_barrier();
                    fma2(wbuf[1], abuf[1]);
                    sched_barrier();
                }
                if (t + 2 <= iters) {
                    advance2();
                    load_w2(wbuf[1]);
                    load_a2(abuf[1]);
                    sched_barrier();
                    fma2(wbuf[0], abuf[0]);
                    sched_barrier();
                    t += 2;
                    if (t < iters) {
                        advance2();
                        wbuf[0][0] = rsg_load128_g(pw0, lane_off);
                        wbuf[0][1] = rsg_load128_g(pw1, lane_off);
                        abuf[0][0] = rsg_load128_g(pa0, lane_off);
                        sched_barrier();
                        fma2(wbuf[1], abuf[1]);
                        sched_barrier();
                        fma1(wbuf[0][0], wbuf[0][1], abuf[0][0]);
                    } else {
                        fma2(wbuf[1], abuf[1]);
                    }
                } else if (t < iters) {
                    advance2();
                    wbuf[1][0] = rsg_load128_g(pw0, lane_off);
                    wbuf[1][1] = rsg_load128_g(pw1, lane_off);
                    abuf[1][0] = rsg_load128_g(pa0, lane_off);
                    sched_barrier();
                    fma2(wbuf[0], abuf[0]);
                    sched_barrier();
                    fma1(wbuf[1][0], wbuf[1][1], abuf[1][0]);
                } else {
                    fma2(wbuf[0], abuf[0]);
                }
            } else {
                const r4d_u32x4 a0 = rsg_load128_g(pa0, lane_off);
                fma1(w0_pre, w1_pre, a0);
            }
        } else if constexpr (BM == 4) {
            const uint8_t* pa[4];
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int rm = m < M ? m : (M - 1);
                pa[m] = (const uint8_t*)(A + (size_t)rm * (size_t)K);
            }
            auto load_w = [&](r4d_u32x4 (&wb)[2]) {
                wb[0] = rsg_load128_g(pw0, lane_off);
                wb[1] = rsg_load128_g(pw1, lane_off);
            };
            auto load_a = [&](r4d_u32x4 (&ab)[4]) {
#pragma unroll
                for (int m = 0; m < 4; ++m) ab[m] = rsg_load128_g(pa[m], lane_off);
            };
            auto advance = [&]() {
                pw0 += kStepBytes;
                pw1 += kStepBytes;
#pragma unroll
                for (int m = 0; m < 4; ++m) pa[m] += kStepBytes;
            };
            auto fma_chunk = [&](const r4d_u32x4 (&wb)[2], const r4d_u32x4 (&ab)[4]) {
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float w0a = bf16w_lo(wb[0][p]), w0b = bf16w_hi(wb[0][p]);
                    const float w1a = bf16w_lo(wb[1][p]), w1b = bf16w_hi(wb[1][p]);
#pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        const float a0 = bf16w_lo(ab[m][p]);
                        const float a1 = bf16w_hi(ab[m][p]);
                        acc[0][m] = __builtin_fmaf(a0, w0a, acc[0][m]);
                        acc[1][m] = __builtin_fmaf(a0, w1a, acc[1][m]);
                        acc[0][m] = __builtin_fmaf(a1, w0b, acc[0][m]);
                        acc[1][m] = __builtin_fmaf(a1, w1b, acc[1][m]);
                    }
                }
            };
            r4d_u32x4 wbuf[2][2];
            r4d_u32x4 abuf[2][4];
            wbuf[0][0] = w0_pre;
            wbuf[0][1] = w1_pre;
            load_a(abuf[0]);
            int t = 1;
            for (; t + 1 < iters; t += 2) {
                advance();
                load_w(wbuf[1]);
                load_a(abuf[1]);
                sched_barrier();
                fma_chunk(wbuf[0], abuf[0]);
                sched_barrier();

                advance();
                load_w(wbuf[0]);
                load_a(abuf[0]);
                sched_barrier();
                fma_chunk(wbuf[1], abuf[1]);
                sched_barrier();
            }
            if (t < iters) {
                advance();
                load_w(wbuf[1]);
                load_a(abuf[1]);
                sched_barrier();
                fma_chunk(wbuf[0], abuf[0]);
                sched_barrier();
                fma_chunk(wbuf[1], abuf[1]);
            } else {
                fma_chunk(wbuf[0], abuf[0]);
            }
        } else {
            /* BM == 8: double-buffer W (`wbuf[2][2]`) and split A into two 4-row halves
             * (`abuf_lo[4]`, `abuf_hi[4]`) so each half prefetches behind the other half's FMAs,
             * cutting activation staging from 64 -> 32 VGPRs and keeping total VGPRs <= 96. */
            const uint8_t* pa[8];
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int rm = m < M ? m : (M - 1);
                pa[m] = (const uint8_t*)(A + (size_t)rm * (size_t)K);
            }
            auto load_w = [&](r4d_u32x4 (&wb)[2]) {
                wb[0] = rsg_load128_g(pw0, lane_off);
                wb[1] = rsg_load128_g(pw1, lane_off);
            };
            auto load_a_lo = [&](r4d_u32x4 (&ab)[4]) {
#pragma unroll
                for (int m = 0; m < 4; ++m) ab[m] = rsg_load128_g(pa[m], lane_off);
            };
            auto load_a_hi = [&](r4d_u32x4 (&ab)[4]) {
#pragma unroll
                for (int m = 0; m < 4; ++m) ab[m] = rsg_load128_g(pa[4 + m], lane_off);
            };
            auto advance_w = [&]() {
                pw0 += kStepBytes;
                pw1 += kStepBytes;
            };
            auto advance_a_lo = [&]() {
#pragma unroll
                for (int m = 0; m < 4; ++m) pa[m] += kStepBytes;
            };
            auto advance_a_hi = [&]() {
#pragma unroll
                for (int m = 0; m < 4; ++m) pa[4 + m] += kStepBytes;
            };
            auto fma_half = [&](const r4d_u32x4 (&wb)[2], const r4d_u32x4 (&ab)[4], int m0) {
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float w0a = bf16w_lo(wb[0][p]), w0b = bf16w_hi(wb[0][p]);
                    const float w1a = bf16w_lo(wb[1][p]), w1b = bf16w_hi(wb[1][p]);
#pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        const float a0 = bf16w_lo(ab[m][p]);
                        const float a1 = bf16w_hi(ab[m][p]);
                        acc[0][m0 + m] = __builtin_fmaf(a0, w0a, acc[0][m0 + m]);
                        acc[1][m0 + m] = __builtin_fmaf(a0, w1a, acc[1][m0 + m]);
                        acc[0][m0 + m] = __builtin_fmaf(a1, w0b, acc[0][m0 + m]);
                        acc[1][m0 + m] = __builtin_fmaf(a1, w1b, acc[1][m0 + m]);
                    }
                }
            };
            r4d_u32x4 wbuf[2][2];
            r4d_u32x4 abuf_lo[4], abuf_hi[4];
            wbuf[0][0] = w0_pre;
            wbuf[0][1] = w1_pre;
            load_a_lo(abuf_lo);
            load_a_hi(abuf_hi);
            int t = 1;
            for (; t + 1 < iters; t += 2) {
                advance_w();
                load_w(wbuf[1]);
                sched_barrier();
                fma_half(wbuf[0], abuf_lo, 0);
                sched_barrier();
                advance_a_lo();
                load_a_lo(abuf_lo);
                sched_barrier();
                fma_half(wbuf[0], abuf_hi, 4);
                sched_barrier();
                advance_a_hi();
                load_a_hi(abuf_hi);

                advance_w();
                load_w(wbuf[0]);
                sched_barrier();
                fma_half(wbuf[1], abuf_lo, 0);
                sched_barrier();
                advance_a_lo();
                load_a_lo(abuf_lo);
                sched_barrier();
                fma_half(wbuf[1], abuf_hi, 4);
                sched_barrier();
                advance_a_hi();
                load_a_hi(abuf_hi);
            }
            if (t < iters) {
                advance_w();
                load_w(wbuf[1]);
                sched_barrier();
                fma_half(wbuf[0], abuf_lo, 0);
                sched_barrier();
                advance_a_lo();
                load_a_lo(abuf_lo);
                sched_barrier();
                fma_half(wbuf[0], abuf_hi, 4);
                sched_barrier();
                advance_a_hi();
                load_a_hi(abuf_hi);
                sched_barrier();
                fma_half(wbuf[1], abuf_lo, 0);
                fma_half(wbuf[1], abuf_hi, 4);
            } else {
                fma_half(wbuf[0], abuf_lo, 0);
                fma_half(wbuf[0], abuf_hi, 4);
            }
        }
    }

    if (r0 < (uint32_t)N) {
        if constexpr (BM == 1) {
            const float s0 = rsg_wave_sum_lo(acc[0][0]);
            const float s1 = rsg_wave_sum_lo(acc[1][0]);
            if (lane == 0u) {
                if (r0 + 1u < (uint32_t)N && (((uintptr_t)lg & 7u) == 0u)) {
                    *(float2*)(lg + r0) = make_float2(s0, s1);
                } else {
                    lg[(size_t)r0] = s0;
                    if (r0 + 1u < (uint32_t)N) lg[(size_t)(r0 + 1u)] = s1;
                }
            }
        } else if constexpr (BM == 4) {
            float flat[8];
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                flat[m]     = acc[0][m];
                flat[4 + m] = acc[1][m];
            }
            const float s = rsg_red8(flat, lane);
            if (lane < 8u) {
                const uint32_t idx = rsg_red8_row(lane);
                const uint32_t r = idx >> 2, m = idx & 3u;
                const uint32_t col = r0 + r;
                if (m < (uint32_t)M && col < (uint32_t)N)
                    lg[(size_t)m * (size_t)lp + (size_t)col] = s;
            }
        } else {
            float flat[16];
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                flat[m]     = acc[0][m];
                flat[8 + m] = acc[1][m];
            }
            const float s = red16(flat, lane);
            if (lane < 16u) {
                const uint32_t idx = red16_row(lane);
                const uint32_t r = idx >> 3, m = idx & 7u;
                const uint32_t col = r0 + r;
                if (m < (uint32_t)M && col < (uint32_t)N)
                    lg[(size_t)m * (size_t)lp + (size_t)col] = s;
            }
        }
    }

    rsg_arrive_and_scatter<OWN, kNW, INV, false, (BM == 1), true>(
        rsg_smem, bias, lg, ids, weights, sorted, off, cnt, inv, ctr, lp, bp, ip, wp, g, prot, tid,
        wave, lane);
    if (CH::on) r4d_chain_done();
}

/* `lg` is neither const nor __restrict__: every block writes it and the last one reads it back.
 * Arrival counter staging reuses `rsg_smem` between the GEMM reduction and the scatter LDS so the
 * kernel keeps zero static LDS and `group_segment_size` stays <= 32 KiB. */
template <int OWN, int MB, uint32_t NW, bool INV, bool MULTI, class CH = R4dUnchained>
__global__ __launch_bounds__(NW * 32) R4D_WAVES(8) void router_sigmoid_gemm_scatter_kernel(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ W,
    const float* __restrict__ bias, float* lg, int* __restrict__ ids,
    float* __restrict__ weights, int32_t* __restrict__ sorted, int32_t* __restrict__ off,
    int32_t* __restrict__ cnt, int32_t* __restrict__ inv, unsigned int* __restrict__ ctr,
    long lp, long bp, long ip, long wp, RsgGeom g, Protect prot) {
    extern __shared__ __align__(16) unsigned char rsg_smem[];
    float* const red = (float*)rsg_smem;
    const uint32_t tid = threadIdx.x, lane = tid & 31u;
    const uint32_t wave = (uint32_t)__builtin_amdgcn_readfirstlane((int)(tid >> 5));

    const int SK = (int)g.sk;
    const int M = (int)g.M;
    const int K = (int)g.K;
    const int N = (int)g.n_expert;
    const int n0 = (int)(blockIdx.x * 16u);

    r4d_u32x4 bw_pre = { 0u, 0u, 0u, 0u };
    if (wave < (uint32_t)SK && n0 < N && K >= 16 && (K / SK) >= 16) {
        const int Ks = K / SK, kbase = (int)wave * Ks;
        const int lr = (int)(lane & 15u);
        const uint32_t kh_el = 8u * (lane >> 4);
        const int wr_lim = (N - 1) - n0;
        const int wr = lr < wr_lim ? lr : wr_lim;
        const uint32_t woff = ((uint32_t)wr * (uint32_t)K + kh_el) * 2u;
        const uint8_t* wbase = (const uint8_t*)(W + (size_t)n0 * (size_t)K + (size_t)kbase);
        bw_pre = rsg_load128(wbase, woff, 0);
    }
    if (CH::on) r4d_chain_wait_vec();

    rsg_v8f acc[MB];
#pragma unroll
    for (int i = 0; i < MB; ++i) acc[i] = (rsg_v8f)(0.f);
    if (wave < (uint32_t)SK)
        rsg_item<MB>(A, W, M, K, N, n0, (int)wave, SK, (int)lane, acc, bw_pre);

    constexpr int kPhaseM = (MB > 2 && NW > 8u) ? 2 : MB;
    rsg_reduce_phase<0, kPhaseM, MB, NW>(red, acc, lg, lp, M, N, n0, SK, tid, wave, lane);
    if constexpr (MB > kPhaseM) {
        lds_barrier();
        rsg_reduce_phase<kPhaseM, MB - kPhaseM, MB, NW>(red, acc, lg, lp, M, N, n0, SK, tid, wave,
                                                        lane);
    }

    rsg_arrive_and_scatter<OWN, NW, INV, MULTI>(rsg_smem, bias, lg, ids, weights, sorted, off, cnt,
                                                inv, ctr, lp, bp, ip, wp, g, prot, tid, wave, lane);
    if (CH::on) r4d_chain_done();
}

/* Per-instance persistent arrival counters, allocated during op declare/init so VRAM accounting
 * tracks them and counters remain zeroed between launches. */
constexpr uint32_t kRsgCtrStride = 16;
constexpr uint32_t kRsgCtrSlots  = 4096;

struct RsgCtrBlock {
    unsigned int* base = nullptr;
    uint32_t next = 0;
    uint32_t live = 0;
    RsgCtrBlock* next_blk = nullptr;
};
struct RsgInst {
    int dev = 0;
    RsgCtrBlock* blk = nullptr;
    unsigned int* ctr = nullptr;
};
std::mutex g_rsg_mu;
std::map<int, RsgCtrBlock*> g_rsg_blocks;

}  // namespace

extern "C" int r4d_rad_router_sigmoid_topk(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 4) return R4D_NO(RAD_E_INVAL);
    const auto &lg = a->t[0], &bias = a->t[1], &ids = a->t[2], &w = a->t[3];
    const long ne = r4d_geti_or(a, "n_expert", 0), k = r4d_geti_or(a, "top_k", 0);
    const float factor = (float)r4d_getf(a, "route_scale", 0);
    if (lg.dtype != RAD_F32 || bias.dtype != RAD_F32 || ids.dtype != RAD_I32 || w.dtype != RAD_F32)
        return R4D_NO(RAD_E_DTYPE);
    if (ne < 1 || ne > 512 || k < 1 || k > 32 || k > ne || !std::isfinite(factor) || factor <= 0 ||
        !lg.data || !bias.data || !ids.data || !w.data || lg.rank != 2 || lg.shape[0] < 1 ||
        lg.shape[0] > 65535 || lg.shape[1] != ne || bias.rank != 1 || bias.shape[0] != ne ||
        ids.rank != 2 || w.rank != 2 || ids.shape[0] != lg.shape[0] || w.shape[0] != lg.shape[0] ||
        ids.shape[1] != k || w.shape[1] != k || lg.stride[1] != 1 || ids.stride[1] != 1 ||
        w.stride[1] != 1 || lg.stride[0] < ne || ids.stride[0] < k || w.stride[0] < k ||
        bias.stride[0] < 1)
        return R4D_NO(RAD_E_SHAPE);
    const int norm = (int)(r4d_geti_or(a, "norm", 0) != 0);
    const int logit_bias = (int)(r4d_geti_or(a, "logit_bias", 0) != 0);
    const bool chain = r4d_geti_or(a, "chain", 0) != 0;
    const long m = lg.shape[0];
    const uint32_t blocks = r4d_cliff_rows((uint32_t)((m + 3) / 4), 1u, 4u);
    const dim3 grid(blocks);
    if (ne <= 9 * 32)
        return R4D_EMIT(stream,
                        (chain ? router_sigmoid_wave_kernel<9, r4dchain>
                               : router_sigmoid_wave_kernel<9, R4dUnchained>),
                        grid, dim3(128), 0, (const float*)lg.data, (const float*)bias.data,
                        (int*)ids.data, (float*)w.data, lg.stride[0], bias.stride[0],
                        ids.stride[0], w.stride[0], (int)m, (int)ne, (int)k, norm, factor,
                        logit_bias);
    return R4D_EMIT(stream,
                    (chain ? router_sigmoid_wave_kernel<16, r4dchain>
                           : router_sigmoid_wave_kernel<16, R4dUnchained>),
                    grid, dim3(128), 0, (const float*)lg.data, (const float*)bias.data,
                    (int*)ids.data, (float*)w.data, lg.stride[0], bias.stride[0], ids.stride[0],
                    w.stride[0], (int)m, (int)ne, (int)k, norm, factor, logit_bias);
}

extern "C" int r4d_rad_router_sigmoid_topk_scatter(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 7) return R4D_NO(RAD_E_INVAL);
    const auto &lg = a->t[0], &bias = a->t[1], &ids = a->t[2], &w = a->t[3];
    const RadTensor *sorted = &a->t[4], *off = &a->t[5], *cnt = &a->t[6];
    const RadTensor* gate = a->n_t > 7 ? r4d_opt(a, 7) : nullptr;
    const RadTensor* inv  = a->n_t > 8 ? r4d_opt(a, 8) : nullptr;
    const long ne = r4d_geti_or(a, "n_expert", 0), k = r4d_geti_or(a, "top_k", 0);
    const long nl = r4d_geti_or(a, "n_local", ne), base = r4d_geti_or(a, "expert_base", 0);
    const float factor = (float)r4d_getf(a, "route_scale", 0);
    if (lg.dtype != RAD_F32 || bias.dtype != RAD_F32 || ids.dtype != RAD_I32 ||
        w.dtype != RAD_F32 || sorted->dtype != RAD_I32 || off->dtype != RAD_I32 ||
        cnt->dtype != RAD_I32 || (gate && gate->dtype != RAD_BF16) ||
        (inv && inv->dtype != RAD_I32))
        return R4D_NO(RAD_E_DTYPE);
    if (ne < 1 || ne > 512 || k < 1 || k > 32 || k > ne || !std::isfinite(factor) || factor <= 0 ||
        !lg.data || !bias.data || !ids.data || !w.data || !sorted->data || !off->data ||
        !cnt->data || lg.rank != 2 || lg.shape[0] < 1 || lg.shape[1] != ne || bias.rank != 1 ||
        bias.shape[0] != ne || ids.rank != 2 || w.rank != 2 || ids.shape[0] != lg.shape[0] ||
        w.shape[0] != lg.shape[0] || ids.shape[1] != k || w.shape[1] != k || lg.stride[1] != 1 ||
        ids.stride[1] != 1 || w.stride[1] != 1 || lg.stride[0] < ne || ids.stride[0] < k ||
        w.stride[0] < k || bias.stride[0] < 1)
        return R4D_NO(RAD_E_SHAPE);
    const long m = lg.shape[0], T = m * k;
    if (T > (long)kScatterSmall || nl < 1 || nl > ne || base < 0 || base + nl > ne ||
        !r4d_contig(sorted) || !r4d_contig(off) || !r4d_contig(cnt) || r4d_numel(sorted) < T ||
        r4d_numel(off) < nl + 1 || r4d_numel(cnt) < nl ||
        (inv && (!r4d_contig(inv) || r4d_numel(inv) < T)))
        return R4D_NO(RAD_E_SHAPE);
    long long grows = 0;
    const long long gp = gate ? r4d_rows_pitch(gate, 1, &grows) : 0;
    if (gate && (gp < 1 || grows < m)) return R4D_NO(RAD_E_SHAPE);
    Protect prot;
    const int prc = protect_of(a, nl, &prot);
    if (prc != RAD_OK) return prc;
    const int norm = (int)(r4d_geti_or(a, "norm", 0) != 0);
    const int logit_bias = (int)(r4d_geti_or(a, "logit_bias", 0) != 0);
    const char* score_s = r4d_gets(a, "score");
    const int score = !score_s || !*score_s || !std::strcmp(score_s, "sigmoid") ? 0
                    : !std::strcmp(score_s, "sqrtsoftplus") ? 1 : -1;
    if (score < 0 || (score == 1 && logit_bias)) return R4D_NO(RAD_E_UNSUPPORTED);
    const int nw = m <= 8 ? 8 : m <= 16 ? 16 : 32;
    const bool chain = r4d_geti_or(a, "chain", 0) != 0;
#define R4D_RSS_I(OWN, NW, INV)                                                                    \
    return R4D_EMIT(stream,                                                                        \
                    (chain ? router_sigmoid_scatter_kernel<OWN, NW, INV, r4dchain>                 \
                           : router_sigmoid_scatter_kernel<OWN, NW, INV, R4dUnchained>),           \
                    dim3(1), dim3((NW) * 32), 0, (const float*)lg.data, (const float*)bias.data,   \
                    (int*)ids.data, (float*)w.data, (int32_t*)sorted->data, (int32_t*)off->data,   \
                    (int32_t*)cnt->data, gate ? (uint16_t*)gate->data : (uint16_t*)nullptr,        \
                    inv ? (int32_t*)inv->data : (int32_t*)nullptr, lg.stride[0], bias.stride[0],   \
                    ids.stride[0], w.stride[0], (long)gp, (int)m, (int)ne, (int)nl, (int)k, norm,  \
                    factor, (int)base, prot, logit_bias, score)
#define R4D_RSS(OWN, NW)                                                                           \
    do {                                                                                           \
        if (inv) R4D_RSS_I(OWN, NW, true);                                                         \
        R4D_RSS_I(OWN, NW, false);                                                                 \
    } while (0)
    if (ne <= 9 * 32) {
        if (nw == 8) R4D_RSS(9, 8u);
        if (nw == 16) R4D_RSS(9, 16u);
        R4D_RSS(9, 32u);
    }
    if (nw == 8) R4D_RSS(16, 8u);
    if (nw == 16) R4D_RSS(16, 16u);
    R4D_RSS(16, 32u);
#undef R4D_RSS
#undef R4D_RSS_I
}

extern "C" int r4d_rad_router_sigmoid_gemm_topk_scatter_init(const RadParam*, int, int, int,
                                                             void** out) {
    if (!out) return RAD_E_INVAL;
    *out = nullptr;
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return RAD_E_DEVICE;
    std::lock_guard<std::mutex> lk(g_rsg_mu);
    RsgCtrBlock*& head = g_rsg_blocks[dev];
    if (!head || head->next >= kRsgCtrSlots) {
        const size_t bytes = (size_t)kRsgCtrSlots * kRsgCtrStride * sizeof(unsigned int);
        void* p = nullptr;
        if (hipMalloc(&p, bytes) != hipSuccess) return RAD_E_NOMEM;
        if (hipMemset(p, 0, bytes) != hipSuccess || hipDeviceSynchronize() != hipSuccess) {
            (void)hipFree(p);
            return RAD_E_DEVICE;
        }
        RsgCtrBlock* nb = new RsgCtrBlock;
        nb->base = (unsigned int*)p;
        nb->next_blk = head;
        head = nb;
    }
    RsgInst* in = new RsgInst;
    in->dev = dev;
    in->blk = head;
    in->ctr = head->base + (size_t)head->next * kRsgCtrStride;
    ++head->next;
    ++head->live;
    *out = in;
    return RAD_OK;
}

extern "C" void r4d_rad_router_sigmoid_gemm_topk_scatter_fini(void* inst) {
    RsgInst* in = (RsgInst*)inst;
    if (!in) return;
    std::lock_guard<std::mutex> lk(g_rsg_mu);
    RsgCtrBlock* blk = in->blk;
    if (blk && blk->live > 0 && --blk->live == 0) {
        int prev = 0;
        const bool moved = hipGetDevice(&prev) == hipSuccess && prev != in->dev &&
                           hipSetDevice(in->dev) == hipSuccess;
        (void)hipFree(blk->base);
        if (moved) (void)hipSetDevice(prev);
        auto it = g_rsg_blocks.find(in->dev);
        if (it != g_rsg_blocks.end()) {
            RsgCtrBlock** pp = &it->second;
            while (*pp && *pp != blk) pp = &(*pp)->next_blk;
            if (*pp == blk) *pp = blk->next_blk;
            if (!it->second) g_rsg_blocks.erase(it);
        }
        delete blk;
    }
    delete in;
}

extern "C" int r4d_rad_router_sigmoid_gemm_topk_scatter(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 9) return R4D_NO(RAD_E_INVAL);
    const RadTensor* x      = r4d_opt(a, 0);
    const RadTensor* w      = r4d_opt(a, 1);
    const RadTensor* bias   = r4d_opt(a, 2);
    const RadTensor* lg     = r4d_opt(a, 3);
    const RadTensor* ids    = r4d_opt(a, 4);
    const RadTensor* ew     = r4d_opt(a, 5);
    const RadTensor* sorted = r4d_opt(a, 6);
    const RadTensor* off    = r4d_opt(a, 7);
    const RadTensor* cnt    = r4d_opt(a, 8);
    const RadTensor* inv    = a->n_t > 9 ? r4d_opt(a, 9) : nullptr;
    if (!x || !w || !lg || !ids || !ew || !sorted || !off || !cnt) return R4D_NO(RAD_E_INVAL);

    const long ne = r4d_geti_or(a, "n_expert", 0), k = r4d_geti_or(a, "top_k", 0);
    const long nl = r4d_geti_or(a, "n_local", ne), base = r4d_geti_or(a, "expert_base", 0);
    const float factor = (float)r4d_getf(a, "route_scale", 0);
    if (x->dtype != RAD_BF16 || w->dtype != RAD_BF16 || (bias && bias->dtype != RAD_F32) ||
        lg->dtype != RAD_F32 || ids->dtype != RAD_I32 || ew->dtype != RAD_F32 ||
        sorted->dtype != RAD_I32 || off->dtype != RAD_I32 || cnt->dtype != RAD_I32 ||
        (inv && inv->dtype != RAD_I32))
        return R4D_NO(RAD_E_DTYPE);

    long long M = 0, K = 0;
    if (r4d_rows_of(x, &M, &K) != RAD_OK) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(x) || !r4d_contig(w)) return R4D_NO(RAD_E_STRIDE);
    if (r4d_geti_or(a, "K", K) != K) return R4D_NO(RAD_E_SHAPE);
    if (M < 1 || M > kRsgMaxM || K < 16 || (K % 16) != 0) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_aligned(x->data, 16) || !r4d_aligned(w->data, 16)) return R4D_NO(RAD_E_ALIGN);
    if (ne < 1 || ne > 512 || k < 1 || k > 32 || k > ne || !std::isfinite(factor) || factor <= 0)
        return R4D_NO(RAD_E_SHAPE);
    if ((uint64_t)ne * (uint64_t)K > UINT32_MAX || (uint64_t)M * (uint64_t)K > UINT32_MAX)
        return R4D_NO(RAD_E_SHAPE);
    if (w->rank != 2 || w->shape[0] != ne || w->shape[1] != K) return R4D_NO(RAD_E_SHAPE);
    if (bias && (bias->rank != 1 || bias->shape[0] != ne || bias->stride[0] < 1))
        return R4D_NO(RAD_E_SHAPE);
    if (lg->rank != 2 || lg->shape[0] != M || lg->shape[1] != ne || lg->stride[1] != 1 ||
        lg->stride[0] < ne || ids->rank != 2 || ew->rank != 2 || ids->shape[0] != M ||
        ew->shape[0] != M || ids->shape[1] != k || ew->shape[1] != k || ids->stride[1] != 1 ||
        ew->stride[1] != 1 || ids->stride[0] < k || ew->stride[0] < k)
        return R4D_NO(RAD_E_SHAPE);
    const long long T = M * k;
    if (T > (long long)kScatterSmall || nl < 1 || nl > ne || base < 0 || base + nl > ne ||
        !r4d_contig(sorted) || !r4d_contig(off) || !r4d_contig(cnt) || r4d_numel(sorted) < T ||
        r4d_numel(off) < nl + 1 || r4d_numel(cnt) < nl ||
        (inv && (!r4d_contig(inv) || r4d_numel(inv) < T)))
        return R4D_NO(RAD_E_SHAPE);

    Protect prot;
    const int prc = protect_of(a, nl, &prot);
    if (prc != RAD_OK) return prc;

    const RsgInst* const inst = (const RsgInst*)a->instance;
    if (!inst || !inst->ctr) return R4D_NO(RAD_E_STATE);
    unsigned int* const ctr = inst->ctr;

    const int norm = (int)(r4d_geti_or(a, "norm", 0) != 0);
    const bool chain = r4d_geti_or(a, "chain", 0) != 0;
    const long bp = bias ? bias->stride[0] : 0;

    RsgGeom g{};
    g.M = (uint32_t)M;
    g.K = (uint32_t)K;
    g.n_expert = (uint32_t)ne;
    g.n_local = (uint32_t)nl;
    g.top_k = (uint32_t)k;
    g.norm = (int32_t)norm;
    g.base = (int32_t)base;
    const char* score_s = r4d_gets(a, "score");
    const int score_code = !score_s || !*score_s || !std::strcmp(score_s, "sigmoid") ? 0
                         : !std::strcmp(score_s, "sqrtsoftplus") ? 1 : -1;
    if (score_code < 0) return R4D_NO(RAD_E_UNSUPPORTED);
    g.score = (int32_t)score_code;
    g.logit_bias = (int32_t)(r4d_geti_or(a, "logit_bias", 0) != 0);
    g.factor = factor;

    /* Skinny-M (`M <= 8`, `K >= 256`, `K % 256 == 0`): 8-wave coalesced K-contiguous GEMV
     * (`grid.x = ceil(ne / 16) <= 32`, <= 256 waves <= chain_room, 1 WG/WGP) avoids WMMA's
     * row-strided weight reads and LDS split-K combine while running single-pass scatter. */
    if (M <= 8 && K >= 256 && (K % 256) == 0) {
        g.sk = 1u;
        const dim3 grid((uint32_t)((ne + 15) / 16));
        const size_t lds = sizeof(RouterScatterLds<8u, false>);
#define R4D_RSGV_I(OWN, BM_, INV)                                                                  \
    return R4D_EMIT(                                                                               \
        stream,                                                                                    \
        (chain ? router_sigmoid_gemv_scatter_kernel<OWN, BM_, INV, r4dchain>                       \
               : router_sigmoid_gemv_scatter_kernel<OWN, BM_, INV, R4dUnchained>),                 \
        grid, dim3(8u * 32u), lds, (const uint16_t*)x->data, (const uint16_t*)w->data,             \
        bias ? (const float*)bias->data : (const float*)0, (float*)lg->data, (int*)ids->data,      \
        (float*)ew->data, (int32_t*)sorted->data, (int32_t*)off->data, (int32_t*)cnt->data,        \
        inv ? (int32_t*)inv->data : (int32_t*)nullptr, ctr, lg->stride[0], bp, ids->stride[0],     \
        ew->stride[0], g, prot)
#define R4D_RSGV(OWN, BM_)                                                                         \
    do {                                                                                           \
        if (inv) R4D_RSGV_I(OWN, BM_, true);                                                       \
        R4D_RSGV_I(OWN, BM_, false);                                                               \
    } while (0)
#define R4D_RSGV_OWN(OWN)                                                                          \
    do {                                                                                           \
        if (M == 1) R4D_RSGV(OWN, 1);                                                              \
        if (M <= 4) R4D_RSGV(OWN, 4);                                                              \
        R4D_RSGV(OWN, 8);                                                                          \
    } while (0)
        if (ne <= 9 * 32) R4D_RSGV_OWN(9);
        R4D_RSGV_OWN(16);
#undef R4D_RSGV_OWN
#undef R4D_RSGV
#undef R4D_RSGV_I
    }

    const uint32_t mb = (uint32_t)((M + 15) / 16);
    const uint32_t ntiles = (uint32_t)((ne + 15) / 16);
    constexpr uint32_t nw = 16u;
    const bool multi_row = mb > 1u;

    const long long k_tiles = K / 16;
    uint32_t sk = 1u;
    for (uint32_t cand : { 16u, 12u, 10u, 8u, 6u, 5u, 4u, 3u, 2u, 1u }) {
        if (cand <= nw && (k_tiles % (long long)cand) == 0) {
            sk = cand;
            break;
        }
    }
    g.sk = sk;

    const uint32_t phase_m = (mb > 2u) ? 2u : mb;
    size_t lds = (size_t)phase_m * (size_t)sk * 256u * sizeof(float);
    const size_t sort_lds = multi_row ? sizeof(RouterScatterLds<16u, true>)
                                      : sizeof(RouterScatterLds<16u, false>);
    lds = std::max(lds, sort_lds);

    const dim3 grid(ntiles);

#define R4D_RSG_I(OWN, MB_, INV, MULT)                                                             \
    return R4D_EMIT(                                                                               \
        stream,                                                                                    \
        (chain ? router_sigmoid_gemm_scatter_kernel<OWN, MB_, 16u, INV, MULT, r4dchain>            \
               : router_sigmoid_gemm_scatter_kernel<OWN, MB_, 16u, INV, MULT, R4dUnchained>),      \
        grid, dim3(16u * 32u), lds, (const uint16_t*)x->data, (const uint16_t*)w->data,            \
        bias ? (const float*)bias->data : (const float*)0, (float*)lg->data, (int*)ids->data,      \
        (float*)ew->data, (int32_t*)sorted->data, (int32_t*)off->data, (int32_t*)cnt->data,        \
        inv ? (int32_t*)inv->data : (int32_t*)nullptr, ctr, lg->stride[0], bp, ids->stride[0],     \
        ew->stride[0], g, prot)
#define R4D_RSG(OWN, MB_, MULT)                                                                    \
    do {                                                                                           \
        if (inv) R4D_RSG_I(OWN, MB_, true, MULT);                                                  \
        R4D_RSG_I(OWN, MB_, false, MULT);                                                          \
    } while (0)
#define R4D_RSG_OWN(OWN)                                                                           \
    do {                                                                                           \
        if (mb == 1u) R4D_RSG(OWN, 1, false);                                                      \
        if (mb == 2u) R4D_RSG(OWN, 2, true);                                                       \
        if (mb == 3u) R4D_RSG(OWN, 3, true);                                                       \
        R4D_RSG(OWN, 4, true);                                                                     \
    } while (0)
    if (ne <= 9 * 32) R4D_RSG_OWN(9);
    R4D_RSG_OWN(16);
#undef R4D_RSG_OWN
#undef R4D_RSG
#undef R4D_RSG_I
}
