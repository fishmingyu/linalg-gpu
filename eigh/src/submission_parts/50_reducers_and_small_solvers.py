# Submission source part 05: Householder reducers, tridiagonal solvers, and small fixed-shape kernels.
# Concatenated in lexical order by scripts/build_submission.py.

def _paired_packed_update_source(source: str, *, wide: bool):
    if wide:
        scalar = '      constexpr int UPDATE_ROWS = 32;\n      constexpr int UPDATE_COLUMNS = 16;\n      const int tile_row = tid / UPDATE_COLUMNS;\n      const int tile_column = tid - tile_row * UPDATE_COLUMNS;\n      for (int row_base = 0; row_base < length; row_base += UPDATE_ROWS) {\n        for (int column_base = 0; column_base < row_base + UPDATE_ROWS;\n             column_base += UPDATE_COLUMNS) {\n          const int i = row_base + tile_row;\n          const int j = column_base + tile_column;\n          if (i < length && j < length && j <= i)\n            a[(begin + i) * (begin + i + 1) / 2 + begin + j] -=\n                v[i] * w[j] + w[i] * v[j];\n        }\n      }'
        paired = '      constexpr int UPDATE_ROWS = 32;\n      constexpr int UPDATE_PAIRS = 16;\n      const int tile_row = tid / UPDATE_PAIRS;\n      const int tile_pair = tid - tile_row * UPDATE_PAIRS;\n      for (int row_base = 0; row_base < length; row_base += UPDATE_ROWS) {\n        for (int column_base = 0; column_base < row_base + UPDATE_ROWS;\n             column_base += 2 * UPDATE_PAIRS) {\n          const int i = row_base + tile_row;\n          const int j = column_base + 2 * tile_pair;\n          if (i < length && j < length && j <= i) {\n            const float vi = v[i];\n            const float wi = w[i];\n            a[(begin + i) * (begin + i + 1) / 2 + begin + j] -=\n                vi * w[j] + wi * v[j];\n            if (j + 1 < length && j + 1 <= i)\n              a[(begin + i) * (begin + i + 1) / 2 + begin + j + 1] -=\n                  vi * w[j + 1] + wi * v[j + 1];\n          }\n        }\n      }'
    else:
        scalar = '      constexpr int UPDATE_TILE = 16;\n      const int tile_row = tid >> 4;\n      const int tile_column = tid & 15;\n      for (int row_base = 0; row_base < length; row_base += UPDATE_TILE) {\n        for (int column_base = 0; column_base <= row_base;\n             column_base += UPDATE_TILE) {\n          const int i = row_base + tile_row;\n          const int j = column_base + tile_column;\n          if (i < length && j < length && j <= i)\n            a[(begin + i) * (begin + i + 1) / 2 + begin + j] -=\n                v[i] * w[j] + w[i] * v[j];\n        }\n      }'
        paired = '      constexpr int UPDATE_ROWS = 16;\n      constexpr int UPDATE_PAIRS = 16;\n      const int tile_row = tid >> 4;\n      const int tile_pair = tid & 15;\n      for (int row_base = 0; row_base < length; row_base += UPDATE_ROWS) {\n        for (int column_base = 0; column_base <= row_base;\n             column_base += 2 * UPDATE_PAIRS) {\n          const int i = row_base + tile_row;\n          const int j = column_base + 2 * tile_pair;\n          if (i < length && j < length && j <= i) {\n            const float vi = v[i];\n            const float wi = w[i];\n            a[(begin + i) * (begin + i + 1) / 2 + begin + j] -=\n                vi * w[j] + wi * v[j];\n            if (j + 1 < length && j + 1 <= i)\n              a[(begin + i) * (begin + i + 1) / 2 + begin + j + 1] -=\n                  vi * w[j + 1] + wi * v[j + 1];\n          }\n        }\n      }'
    if scalar not in source:
        raise RuntimeError('packed update template changed')
    return source.replace(scalar, paired, 1)


_E148_SOLVE176_NAME = 'e148_solve176_cluster2'
_E148_N176_TRI = 176 * 177 // 2
_E148_SOLVE176_SHARED_BYTES = (_E148_N176_TRI + 5 * 176 + 16) * 4
_E185_N176_BLOCK4_REDUCE_NAME = 'e185_reduce176_block4'
_E185_N176_BLOCK4_SHARED_BYTES = (176 * 180 + 2 * 4 * 176 + 176 + 32 + 2 * 4) * 4
_E185_N176_BLOCK4_REDUCE_SOURCE = '\n#include <cuda_runtime.h>\nconstexpr int N=176,TRI=N*(N+1)/2,B=4;\nextern "C" __global__ __launch_bounds__(768,1)\nvoid e185_reduce176_block4(const float*__restrict__ input,\n float*__restrict__ saved,float*__restrict__ dout,float*__restrict__ eout,\n unsigned long long*__restrict__ timers){\n int mid=blockIdx.x,tid=threadIdx.x,warp=tid>>5,lane=tid&31;\n extern __shared__ float sm[];\n float*a=sm,*V=a+TRI,*W=V+B*N,*xvec=W+B*N,*scratch=xvec+N;\n float*coeff_a=scratch+32,*coeff_b=coeff_a+B;\n const float*src=input+(long long)mid*N*N;\n float*sv=saved+(long long)mid*N*N;\n for(int row=0;row<N;++row)if(tid<=row)\n   a[row*(row+1)/2+tid]=src[row*N+tid];\n __syncthreads();\n if(tid==0)timers[mid*5]=clock64();\n for(int panel=0;panel<N-2;panel+=B){\n  int count=min(B,N-2-panel);\n  #pragma unroll\n  for(int p=0;p<B;++p){\n   if(p>=count)break;\n   int col=panel+p,begin=col+1,length=N-begin;\n   float local=0.f;\n   for(int i=tid;i<length;i+=blockDim.x){\n    int row=begin+i;\n    float value=a[row*(row+1)/2+col];\n    #pragma unroll\n    for(int h=0;h<B;++h)if(h<p)\n      value-=V[h*N+row]*W[h*N+col]+W[h*N+row]*V[h*N+col];\n    xvec[i]=value;\n    local=fmaf(value,value,local);\n   }\n   #pragma unroll\n   for(int sh=16;sh;sh>>=1)\n     local+=__shfl_down_sync(0xffffffff,local,sh);\n   if(lane==0)scratch[warp]=local;\n   __syncthreads();\n   float total=tid<24?scratch[tid]:0.f;\n   if(tid<32){\n    #pragma unroll\n    for(int sh=16;sh;sh>>=1)\n      total+=__shfl_down_sync(0xffffffff,total,sh);\n    if(tid==0)scratch[0]=total;\n   }\n   __syncthreads();\n   float norm=sqrtf(scratch[0]),first=xvec[0];\n   float beta=-copysignf(norm,first);\n   float rn=sqrtf(fmaxf(2.f*norm*(norm+fabsf(first)),0.f));\n   float inv=rn>0.f?1.f/rn:0.f;\n   if(tid==0){\n    eout[mid*N+col]=beta;\n    float dv=a[col*(col+1)/2+col];\n    #pragma unroll\n    for(int h=0;h<B;++h)if(h<p)\n      dv-=2.f*V[h*N+col]*W[h*N+col];\n    dout[mid*N+col]=dv;\n   }\n   for(int i=tid;i<length;i+=blockDim.x){\n    float value=xvec[i];\n    if(i==0)value-=beta;\n    value*=inv;\n    V[p*N+begin+i]=value;\n    sv[col*N+begin+i]=value;\n   }\n   __syncthreads();\n   if(warp<p){\n    float da=0.f,db=0.f;\n    for(int i=lane;i<length;i+=32){\n     int row=begin+i;\n     da=fmaf(W[warp*N+row],V[p*N+row],da);\n     db=fmaf(V[warp*N+row],V[p*N+row],db);\n    }\n    #pragma unroll\n    for(int sh=16;sh;sh>>=1){\n     da+=__shfl_down_sync(0xffffffff,da,sh);\n     db+=__shfl_down_sync(0xffffffff,db,sh);\n    }\n    if(lane==0){coeff_a[warp]=da;coeff_b[warp]=db;}\n   }\n   __syncthreads();\n   constexpr int G=4;\n   int mlane=tid&(G-1),row=tid/G;\n   float product=0.f;\n   if(row<length){\n    int gr=begin+row;\n    for(int j=mlane;j<length;j+=G){\n     int gc=begin+j,rr=gr>=gc?gr:gc,cc=gr>=gc?gc:gr;\n     product=fmaf(a[rr*(rr+1)/2+cc],V[p*N+gc],product);\n    }\n   }\n   #pragma unroll\n   for(int sh=G/2;sh;sh>>=1)\n     product+=__shfl_down_sync(0xffffffff,product,sh);\n   float lp=0.f;\n   if(mlane==0&&row<length){\n    int gr=begin+row;\n    #pragma unroll\n    for(int h=0;h<B;++h)if(h<p)\n      product-=V[h*N+gr]*coeff_a[h]+W[h*N+gr]*coeff_b[h];\n    W[p*N+gr]=product;\n    lp=V[p*N+gr]*product;\n   }\n   #pragma unroll\n   for(int sh=16;sh;sh>>=1)\n     lp+=__shfl_down_sync(0xffffffff,lp,sh);\n   if(lane==0)scratch[warp]=lp;\n   __syncthreads();\n   total=tid<24?scratch[tid]:0.f;\n   if(tid<32){\n    #pragma unroll\n    for(int sh=16;sh;sh>>=1)\n      total+=__shfl_down_sync(0xffffffff,total,sh);\n    if(tid==0)scratch[0]=total;\n   }\n   __syncthreads();\n   float projection=scratch[0];\n   for(int i=tid;i<length;i+=blockDim.x){\n    int gr=begin+i;\n    W[p*N+gr]=2.f*(W[p*N+gr]-projection*V[p*N+gr]);\n   }\n   __syncthreads();\n  }\n  int begin=panel+count,length=N-begin;\n  constexpr int PAIRS=16,ROWS=48;\n  int tr=tid/PAIRS,tp=tid-tr*PAIRS;\n  for(int rb=0;rb<length;rb+=ROWS)\n   for(int cb=0;cb<rb+ROWS;cb+=2*PAIRS){\n    int i=rb+tr,j=cb+2*tp;\n    if(i<length&&j<length&&j<=i){\n     int gr=begin+i,gc=begin+j;\n     int packed=gr*(gr+1)/2+gc;\n     float value0=a[packed];\n     bool paired=j+1<length&&j+1<=i;\n     float value1=paired?a[packed+1]:0.f;\n     #pragma unroll\n     for(int h=0;h<B;++h)if(h<count){\n      float vi=V[h*N+gr],wi=W[h*N+gr];\n      value0-=vi*W[h*N+gc]+wi*V[h*N+gc];\n      if(paired)value1-=vi*W[h*N+gc+1]+wi*V[h*N+gc+1];\n     }\n     a[packed]=value0;\n     if(paired)a[packed+1]=value1;\n    }\n   }\n  __syncthreads();\n }\n if(tid==0){\n  eout[mid*N+N-2]=a[(N-1)*N/2+N-2];\n  eout[mid*N+N-1]=0.f;\n  dout[mid*N+N-2]=a[(N-2)*(N-1)/2+N-2];\n  dout[mid*N+N-1]=a[(N-1)*N/2+N-1];\n  timers[mid*5+1]=clock64();\n }\n}\n'


def _e185_reduce176_block4_source():
    source = _E185_N176_BLOCK4_REDUCE_SOURCE.replace(
        'constexpr int N=176,TRI=N*(N+1)/2,B=4;',
        'constexpr int N=176,STRIDE=180,TRI=N*STRIDE,B=4;',
        1,
    ).replace(
        ' for(int row=0;row<N;++row)if(tid<=row)\n   a[row*(row+1)/2+tid]=src[row*N+tid];',
        ' for(int index=tid;index<N*N;index+=blockDim.x){\n   int row=index/N,col=index-row*N;\n   if(col<=row)a[row*STRIDE+col]=src[index];\n }',
        1,
    )
    for old, new in (
        ('a[row*(row+1)/2+col]', 'a[row*STRIDE+col]'),
        ('a[col*(col+1)/2+col]', 'a[col*STRIDE+col]'),
        ('a[rr*(rr+1)/2+cc]', 'a[rr*STRIDE+cc]'),
        ('a[packed]', 'a[gr*STRIDE+gc]'),
        ('a[packed+1]', 'a[gr*STRIDE+gc+1]'),
        ('a[(N-1)*N/2+N-2]', 'a[(N-1)*STRIDE+N-2]'),
        ('a[(N-2)*(N-1)/2+N-2]', 'a[(N-2)*STRIDE+N-2]'),
        ('a[(N-1)*N/2+N-1]', 'a[(N-1)*STRIDE+N-1]'),
    ):
        source = source.replace(old, new)
    source = source.replace('     int packed=gr*(gr+1)/2+gc;\n', '')
    return source


@memo(maxsize=1)
def _e185_reduce176_block4_kernel():
    return CUDAKernel(
        _fast_nvrtc_compile(_e185_reduce176_block4_source(), _E185_N176_BLOCK4_REDUCE_NAME),
        _E185_N176_BLOCK4_REDUCE_NAME,
    )


_E1630_REDUCE176_NAME = 'e1630_reduce176_fused_conditional_scale'


def _e2775_chain_reduce176_source(source: str):
    """Keep the current panel reflector's norm/projection on warp zero."""
    norm_begin = source.index(
        '   float local=0.f;\n'
        '   for(int i=tid;i<length;i+=blockDim.x){'
    )
    norm_end_marker = '   __syncthreads();\n   if(warp<p){'
    norm_end = source.index(norm_end_marker, norm_begin)
    warp_norm = '''   if(warp==0){
    float local=0.f;
    for(int i=lane;i<length;i+=32){
     int row=begin+i;
     float value=a[row*STRIDE+col];
     #pragma unroll
     for(int h=0;h<B;++h)if(h<p)
       value-=V[h*N+row]*W[h*N+col]+W[h*N+row]*V[h*N+col];
     xvec[i]=value;
     local=fmaf(value,value,local);
    }
    #pragma unroll
    for(int sh=16;sh;sh>>=1)
      local+=__shfl_down_sync(0xffffffff,local,sh);
    float total=__shfl_sync(0xffffffff,local,0);
    float norm=sqrtf(total),first=xvec[0];
    float beta=-copysignf(norm,first);
    float rn=sqrtf(fmaxf(2.f*norm*(norm+fabsf(first)),0.f));
    float inv=rn>0.f?1.f/rn:0.f;
    if(lane==0){
     eout[mid*N+col]=beta;
     float dv=a[col*STRIDE+col];
     #pragma unroll
     for(int h=0;h<B;++h)if(h<p)
       dv-=2.f*V[h*N+col]*W[h*N+col];
     dout[mid*N+col]=dv;
    }
    for(int i=lane;i<length;i+=32){
     float value=xvec[i];
     if(i==0)value-=beta;
     value*=inv;
     V[p*N+begin+i]=value;
     sv[col*N+begin+i]=value;
    }
   }
   __syncthreads();'''
    source = source[:norm_begin] + warp_norm + source[
        norm_end + len('   __syncthreads();'):]

    projection_begin = source.index(
        '   #pragma unroll\n'
        '   for(int sh=16;sh;sh>>=1)\n'
        '     lp+=__shfl_down_sync(0xffffffff,lp,sh);'
    )
    projection_end = source.index('  }\n  int begin=panel', projection_begin)
    chain_projection = '''   #pragma unroll
   for(int sh=16;sh;sh>>=1)
     lp+=__shfl_down_sync(0xffffffff,lp,sh);
   if(lane==0)scratch[warp]=lp;
   __syncthreads();
   if(warp==0){
    float projection=0.f;
    #pragma unroll
    for(int item=0;item<24;++item)projection+=scratch[item];
    for(int i=lane;i<length;i+=32){
     int gr=begin+i;
     W[p*N+gr]=2.f*(W[p*N+gr]-projection*V[p*N+gr]);
    }
   }
   // Warp zero immediately consumes W for the next reflector.  The full CTA
   // only rendezvous at the panel boundary before the trailing update.
   if(p==count-1)__syncthreads();
'''
    source = source[:projection_begin] + chain_projection + source[projection_end:]
    source = source.replace(
        '   __syncthreads();\n   constexpr int G=4;',
        '   constexpr int G=4;',
        1,
    )
    source = source.replace(
        '   float lp=0.f;\n   if(mlane==0&&row<length){',
        '   __syncthreads();\n   float lp=0.f;\n   if(mlane==0&&row<length){',
        1,
    )
    return source


def _e1630_reduce176_source():
    source = _e185_reduce176_block4_source().replace(
        _E185_N176_BLOCK4_REDUCE_NAME, _E1630_REDUCE176_NAME, 1
    )
    old_signature = ' float*__restrict__ saved,float*__restrict__ dout,float*__restrict__ eout,\n unsigned long long*__restrict__ timers){'
    new_signature = ' float*__restrict__ saved,float*__restrict__ dout,float*__restrict__ eout,\n float*__restrict__ scales,unsigned long long*__restrict__ timers){'
    if source.count(old_signature) != 1:
        raise RuntimeError('E1630 reducer signature anchor changed')
    source = source.replace(old_signature, new_signature, 1)
    old_load = ' for(int index=tid;index<N*N;index+=blockDim.x){\n   int row=index/N,col=index-row*N;\n   if(col<=row)a[row*STRIDE+col]=src[index];\n }\n __syncthreads();'
    new_load = ' float local_maximum=0.f;\n for(int index=tid;index<N*N;index+=blockDim.x){\n   int row=index/N,col=index-row*N;\n   float value=src[index];\n   local_maximum=fmaxf(local_maximum,fabsf(value));\n   if(col<=row)a[row*STRIDE+col]=value;\n }\n #pragma unroll\n for(int sh=16;sh;sh>>=1)\n   local_maximum=fmaxf(local_maximum,\n     __shfl_down_sync(0xffffffff,local_maximum,sh));\n if(lane==0)scratch[warp]=local_maximum;\n __syncthreads();\n float maximum=tid<24?scratch[tid]:0.f;\n if(tid<32){\n   #pragma unroll\n   for(int sh=16;sh;sh>>=1)\n     maximum=fmaxf(maximum,__shfl_down_sync(0xffffffff,maximum,sh));\n   if(tid==0){\n     float scale=maximum>0.f&&(maximum<1.0e-4f||maximum>1.0e4f)\n       ?maximum:1.f;\n     scratch[0]=1.f/scale;\n     scales[mid]=scale;\n   }\n }\n __syncthreads();\n float inverse_scale=scratch[0];\n for(int index=tid;index<N*N;index+=blockDim.x){\n   int row=index/N,col=index-row*N;\n   if(col<=row)a[row*STRIDE+col]*=inverse_scale;\n }\n __syncthreads();'
    if source.count(old_load) != 1:
        raise RuntimeError('E1630 reducer input anchor changed')
    source = source.replace(old_load, new_load, 1)
    source = _e2775_chain_reduce176_source(source)
    # Keep the chain reducer's shorter warp-zero norm/projection path, but
    # restore the coefficient rendezvous before A @ v.  This is the E2777
    # safe-chain placement: moving (rather than deleting) the later barrier
    # prevents an incomplete reflector from reaching the trailing update.
    coefficient = '   constexpr int G=4;'
    if source.count(coefficient) != 1:
        raise RuntimeError('n176 safe-chain coefficient barrier changed')
    source = source.replace(
        coefficient, '   __syncthreads();\n   constexpr int G=4;', 1
    )
    late = '   __syncthreads();\n   float lp=0.f;'
    if source.count(late) != 1:
        raise RuntimeError('n176 safe-chain late barrier changed')
    return source.replace(late, '   float lp=0.f;', 1)


@memo(maxsize=1)
def _e1630_reduce176_kernel():
    return CUDAKernel(
        _fast_nvrtc_compile(_e1630_reduce176_source(), _E1630_REDUCE176_NAME), _E1630_REDUCE176_NAME
    )


def _parallelize_n176_adjacent_mgs(source: str):
    old = '  // Ordered MGS is local for all but the single rank boundary.  The two CTAs\n  // process their independent contiguous ranges concurrently.\n  for (int local_eigen = 1; local_eigen < HALF; ++local_eigen) {\n    const int eigen_column = first_row + local_eigen;\n    const float gap = output_l[matrix_id * N + eigen_column] -\n        output_l[matrix_id * N + eigen_column - 1];\n    if (gap < 5.0e-3f) {\n      if (tid == 0) {\n        float dot = 0.0f;\n        for (int row = 0; row < N; ++row)\n          dot += q[row * HALF + local_eigen - 1] *\n              q[row * HALF + local_eigen];\n        partial[0] = dot;\n      }\n      __syncthreads();\n      const float dot = partial[0];\n      const float inverse_norm = rsqrtf(fmaxf(1.0f - dot * dot, 1.0e-12f));\n      for (int row = tid; row < N; row += blockDim.x)\n        q[row * HALF + local_eigen] =\n            (q[row * HALF + local_eigen] -\n             dot * q[row * HALF + local_eigen - 1]) * inverse_norm;\n      __syncthreads();\n    }\n  }\n'
    new = '  // Adjacent close pairs form a path.  Its two parity colors are\n  // independent, so the active warps repair disjoint pairs concurrently\n  // instead of serializing one scalar dot and two CTA barriers per accepted\n  // gap.\n  const int local_warp = tid >> 5;\n  const int local_lane = tid & 31;\n  #pragma unroll\n  for (int parity = 0; parity < 2; ++parity) {\n    for (int local_eigen = 1 + parity + 2 * local_warp;\n         local_eigen < HALF; local_eigen += 16) {\n      const int eigen_column = first_row + local_eigen;\n      const float gap = output_l[matrix_id * N + eigen_column] -\n          output_l[matrix_id * N + eigen_column - 1];\n      if (gap < 5.0e-3f) {\n        float dot = 0.0f;\n        for (int row = local_lane; row < N; row += 32)\n          dot += q[row * HALF + local_eigen - 1] *\n              q[row * HALF + local_eigen];\n        #pragma unroll\n        for (int offset = 16; offset > 0; offset >>= 1)\n          dot += __shfl_down_sync(0xffffffff, dot, offset);\n        dot = __shfl_sync(0xffffffff, dot, 0);\n        const float inverse_norm = rsqrtf(\n            fmaxf(1.0f - dot * dot, 1.0e-12f));\n        for (int row = local_lane; row < N; row += 32)\n          q[row * HALF + local_eigen] =\n              (q[row * HALF + local_eigen] -\n               dot * q[row * HALF + local_eigen - 1]) * inverse_norm;\n      }\n    }\n    __syncthreads();\n  }\n'
    if source.count(old) != 1:
        raise RuntimeError('n176 adjacent MGS template changed')
    return source.replace(old, new, 1)


def _e2337_cluster_coarse_sturm(
    source: str, *, steps: int, probes: int, fine_steps: int, levels: int
):
    """Build one monotone Sturm table per two-CTA solve cluster."""
    cluster_barrier = (
        'cluster.sync();'
        if 'cg::cluster_group cluster' in source
        else 'asm volatile("barrier.cluster.arrive.aligned;" ::: "memory");\n'
             '  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");'
    )
    old = f'''  if (tid < HALF) {{
    const int eigen_index = first_row + tid;
    float lower = partial0[0];
    float upper = partial0[1];
    #pragma unroll
    for (int step = 0; step < {steps}; ++step) {{'''
    coarse = f'''  const float global_lower = partial0[0];
  const float global_upper = partial0[1];
  const float coarse_step =
      (global_upper - global_lower) * (1.0f / {probes + 1}.0f);
  if (rank == 0 && tid < {probes}) {{
    const float coarse_shift = global_lower + (tid + 1) * coarse_step;
    float coarse_pivot = diagonal[0] - coarse_shift;
    int coarse_count = coarse_pivot < 0.0f;
    #pragma unroll 1
    for (int row = 1; row < N; ++row) {{
      if (fabsf(coarse_pivot) < 1.0e-12f)
        coarse_pivot = copysignf(
            1.0e-12f, coarse_pivot == 0.0f ? -1.0f : coarse_pivot);
      coarse_pivot = diagonal[row] - coarse_shift
          - off_diagonal[row - 1] * off_diagonal[row - 1] / coarse_pivot;
      coarse_count += coarse_pivot < 0.0f;
    }}
    partial[2 + tid] = (float)coarse_count;
  }}
  {cluster_barrier}
  if (tid < HALF) {{
    const int eigen_index = first_row + tid;
    int low_probe = -1;
    int high_probe = {probes};
    #pragma unroll
    for (int level = 0; level < {levels}; ++level) {{
      if (high_probe - low_probe > 1) {{
        const int middle = (low_probe + high_probe) >> 1;
        if ((int)partial0[2 + middle] <= eigen_index) low_probe = middle;
        else high_probe = middle;
      }}
    }}
    float lower = low_probe < 0 ? global_lower
        : global_lower + (low_probe + 1) * coarse_step;
    float upper = high_probe >= {probes} ? global_upper
        : global_lower + (high_probe + 1) * coarse_step;
    #pragma unroll
    for (int step = 0; step < {fine_steps}; ++step) {{'''
    if source.count(old) != 1:
        raise RuntimeError('E2337 cluster coarse Sturm anchor changed')
    return source.replace(old, coarse, 1)


_E2775_N176_DIRECT_STORE = '''  // Sturm bisection emits ascending eigenvalues.  Store each CTA's complete
  // column tile directly; no cross-CTA permutation is required.
  for (int index = tid; index < HALF * N; index += blockDim.x) {
    const int row = index / HALF;
    const int local_eigen = index - row * HALF;
    const int eigen_column = first_row + local_eigen;
    output_q[(matrix_id * N + row) * N + eigen_column] =
        q[row * HALF + local_eigen];
  }
  cluster.sync();
  if (rank == 0 && tid == 0) timers[matrix_id * 5 + 4] = clock64();
}'''


_E2775_N176_CERTIFIED_STORE = '''  // Sturm bisection emits ascending eigenvalues.  Store each CTA's complete
  // column tile directly; no cross-CTA permutation is required.
  for (int index = tid; index < HALF * N; index += blockDim.x) {
    const int row = index / HALF;
    const int local_eigen = index - row * HALF;
    const int eigen_column = first_row + local_eigen;
    output_q[(matrix_id * N + row) * N + eigen_column] =
        q[row * HALF + local_eigen];
  }

  if (tid == 0) *reinterpret_cast<int*>(partial) = 0;
  __syncthreads();
  if (tid < HALF) {
    float norm = 0.0f;
    float adjacent = 0.0f;
    #pragma unroll 1
    for (int row = 0; row < N; ++row) {
      const float x = q[row * HALF + tid];
      norm = fmaf(x, x, norm);
      if (tid + 1 < HALF)
        adjacent = fmaf(x, q[row * HALF + tid + 1], adjacent);
    }
    if (!isfinite(norm) || fabsf(norm - 1.0f) > 2.0e-3f
        || !isfinite(adjacent) || fabsf(adjacent) > 1.2e-3f)
      atomicExch(reinterpret_cast<int*>(partial), 1);
  }
  __syncthreads();
  __threadfence();
  cluster.sync();

  if (rank == 0 && tid == 0) {
    bool safe = *reinterpret_cast<int*>(partial) == 0;
    const int remote_unsafe = *reinterpret_cast<int*>(
        cluster.map_shared_rank(partial, 1));
    safe = safe && remote_unsafe == 0;
    int run = 0, maximum_run = 0;
    float previous = output_l[matrix_id * N];
    float spectrum_scale = fabsf(previous);
    safe = safe && isfinite(previous);
    #pragma unroll
    for (int index = 1; index < N; ++index) {
      const float current = output_l[matrix_id * N + index];
      const float gap = current - previous;
      safe = safe && isfinite(current) && gap >= 0.0f;
      spectrum_scale = fmaxf(spectrum_scale, fabsf(current));
      run = gap < 5.0e-3f ? run + 1 : 0;
      maximum_run = max(maximum_run, run);
      previous = current;
    }
    float boundary = 0.0f;
    #pragma unroll 1
    for (int row = 0; row < N; ++row)
      boundary = fmaf(output_q[(matrix_id * N + row) * N + HALF - 1],
                      output_q[(matrix_id * N + row) * N + HALF], boundary);
    safe = safe && maximum_run <= 6
        && spectrum_scale >= 1.0e-8f && spectrum_scale <= 1.0e8f
        && isfinite(boundary) && fabsf(boundary) <= 1.2e-3f;
    flags[matrix_id] = safe ? 0 : 1;
    timers[matrix_id * 5 + 4] = clock64();
  }
  // Rank 1 must retain its DSM allocation until rank 0 consumed the bit.
  cluster.sync();
}'''


def _e2783_n176_central_refinement(source: str):
    """Spend the 23rd Sturm bit only on the spectrum's failure-bearing middle."""
    old = '''    #pragma unroll
    for (int step = 0; step < 16; ++step) {
      const float midpoint = 0.5f * (lower + upper);
      float pivot = diagonal[0] - midpoint;
      int count = pivot < 0.0f;
      for (int i = 1; i < N; ++i) {
        if (fabsf(pivot) < 1.0e-12f)
          pivot = copysignf(1.0e-12f, pivot == 0.0f ? -1.0f : pivot);
        pivot = diagonal[i] - midpoint -
            off_diagonal[i - 1] * off_diagonal[i - 1] / pivot;
        count += pivot < 0.0f;
      }
      if (count <= eigen_index) lower = midpoint;
      else upper = midpoint;
    }'''
    new = '''    #pragma unroll
    for (int step = 0; step < 17; ++step) {
      if (step < 16 || (eigen_index >= 48 && eigen_index < 128)) {
        const float midpoint = 0.5f * (lower + upper);
        float pivot = diagonal[0] - midpoint;
        int count = pivot < 0.0f;
        for (int i = 1; i < N; ++i) {
          if (fabsf(pivot) < 1.0e-12f)
            pivot = copysignf(1.0e-12f, pivot == 0.0f ? -1.0f : pivot);
          pivot = diagonal[i] - midpoint -
              off_diagonal[i - 1] * off_diagonal[i - 1] / pivot;
          count += pivot < 0.0f;
        }
        if (count <= eigen_index) lower = midpoint;
        else upper = midpoint;
      }
    }'''
    if source.count(old) != 1:
        raise RuntimeError('E2783 central Sturm refinement changed')
    return source.replace(old, new, 1)


@memo(maxsize=None)
def _e1762_solve176_pdl_kernel(
    sturm_steps: int = 23, fused_certificate: bool = False
):
    suffix = '_fused_certificate' if fused_certificate else ''
    name = f"e1762_solve176_step{sturm_steps}_pdl_wy_builder{suffix}"
    source = (
        _e107_solve160_source()
        .replace('constexpr int N = 160;', 'constexpr int N = 176;')
        .replace('constexpr int HALF = 80;', 'constexpr int HALF = 88;')
        .replace(_E107_SOLVE160_NAME, name)
        .replace('__launch_bounds__(384, 4)', '__launch_bounds__(256, 1)')
    )
    if source.count('step < 24') != 1:
        raise RuntimeError('E1762 Sturm schedule changed')
    source = source.replace('step < 24', f"step < {sturm_steps}", 1)
    source = _parallelize_n176_adjacent_mgs(source)
    anchor = '  const int matrix_id = blockIdx.x >> 1;\n  const int tid = threadIdx.x;'
    replacement = '  const int matrix_id = blockIdx.x >> 1;\n  const int tid = threadIdx.x;\n  if (tid == 0)\n    asm volatile("griddepcontrol.launch_dependents;" :::);'
    if source.count(anchor) != 1:
        raise RuntimeError('E1762 solve entry changed')
    source = source.replace(anchor, replacement, 1)
    source = _e2337_cluster_coarse_sturm(
        source, steps=sturm_steps, probes=64,
        fine_steps=sturm_steps - 6, levels=7,
    )
    if fused_certificate:
        if sturm_steps != 22:
            raise ValueError('fused n176 certificate expects the 22+central schedule')
        source = _e2783_n176_central_refinement(source)
        signature = '    unsigned long long* __restrict__ timers) {'
        replacement = (
            '    unsigned long long* __restrict__ timers,\n'
            '    int* __restrict__ flags) {'
        )
        if source.count(signature) != 1:
            raise RuntimeError('E2775 n176 solve signature changed')
        source = source.replace(signature, replacement, 1)
        if source.count(_E2775_N176_DIRECT_STORE) != 1:
            raise RuntimeError('E2775 n176 solve store changed')
        source = source.replace(
            _E2775_N176_DIRECT_STORE, _E2775_N176_CERTIFIED_STORE, 1
        )
    return CUDAKernel(_fast_nvrtc_compile(source, name), name)


_E1630_N176_JACOBI_NAME = 'e1630_n176_device_jacobi_s8_scaled'
_E1630_N176_JACOBI_SOURCE = '\n#include <cuda_runtime.h>\nextern "C" __global__ __launch_bounds__(256, 1)\nvoid e1630_n176_device_jacobi_s8_scaled(\n    const float* __restrict__ diagonal,\n    const float* __restrict__ off,\n    float* __restrict__ vectors,\n    float* __restrict__ values,\n    float* __restrict__ q_workspace,\n    const float* __restrict__ scales,\n    int batch) {\n  constexpr int N = 176;\n  constexpr int PAIRS = N / 2;\n  constexpr int SWEEPS = 8;\n  const int matrix = blockIdx.x;\n  const int tid = threadIdx.x;\n  if (matrix >= batch) return;\n  __shared__ int unsafe;\n  __shared__ int order[N];\n  __shared__ int next_order[N];\n  __shared__ int sorted[N];\n  __shared__ float cosine[PAIRS];\n  __shared__ float sine[PAIRS];\n  extern __shared__ float a[];\n  const long long vector_base = (long long)matrix * N * N;\n  const long long value_base = (long long)matrix * N;\n  const float matrix_scale = scales[matrix];\n\n  if (tid == 0) {\n    bool safe = true;\n    int run = 0, maximum_run = 0;\n    float previous = values[value_base];\n    float spectrum_scale = fabsf(previous);\n    safe = safe && isfinite(previous);\n    #pragma unroll\n    for (int index = 1; index < N; ++index) {\n      const float current = values[value_base + index];\n      const float gap = current - previous;\n      safe = safe && isfinite(current) && gap >= 0.0f;\n      spectrum_scale = fmaxf(spectrum_scale, fabsf(current));\n      run = gap < 5.0e-3f ? run + 1 : 0;\n      maximum_run = max(maximum_run, run);\n      previous = current;\n    }\n    safe = safe && maximum_run <= 6\n        && spectrum_scale >= 1.0e-8f && spectrum_scale <= 1.0e8f;\n    unsafe = !safe;\n  }\n  __syncthreads();\n  if (!unsafe) {\n    if (tid < N) values[value_base + tid] *= matrix_scale;\n    return;\n  }\n\n  for (int index = tid; index < N * N; index += blockDim.x) {\n    const int row = index / N;\n    const int column = index - row * N;\n    float value = 0.0f;\n    if (row == column) value = diagonal[value_base + row];\n    else if (row + 1 == column) value = off[value_base + row];\n    else if (column + 1 == row) value = off[value_base + column];\n    a[index] = value;\n    q_workspace[vector_base + index] = row == column ? 1.0f : 0.0f;\n  }\n  if (tid < N) order[tid] = tid;\n  __syncthreads();\n\n  #pragma unroll 1\n  for (int sweep = 0; sweep < SWEEPS; ++sweep) {\n    #pragma unroll 1\n    for (int round = 0; round < N - 1; ++round) {\n      if (tid < PAIRS) {\n        const int p = order[tid];\n        const int q = order[N - 1 - tid];\n        const float app = a[p * N + p];\n        const float aqq = a[q * N + q];\n        const float apq = 0.5f * (a[p * N + q] + a[q * N + p]);\n        float c = 1.0f, s = 0.0f;\n        if (apq != 0.0f && isfinite(apq)) {\n          const float tau = (aqq - app) / (2.0f * apq);\n          const float t = copysignf(1.0f, tau)\n              / (fabsf(tau) + sqrtf(1.0f + tau * tau));\n          c = rsqrtf(1.0f + t * t);\n          s = t * c;\n        }\n        cosine[tid] = c;\n        sine[tid] = s;\n      }\n      __syncthreads();\n      for (int index = tid; index < N * PAIRS; index += blockDim.x) {\n        const int row = index / PAIRS;\n        const int pair = index - row * PAIRS;\n        const int p = order[pair];\n        const int q = order[N - 1 - pair];\n        const float c = cosine[pair], s = sine[pair];\n        const float x = a[row * N + p], y = a[row * N + q];\n        a[row * N + p] = fmaf(-s, y, c * x);\n        a[row * N + q] = fmaf( s, x, c * y);\n      }\n      __syncthreads();\n      for (int index = tid; index < N * PAIRS; index += blockDim.x) {\n        const int column = index / PAIRS;\n        const int pair = index - column * PAIRS;\n        const int p = order[pair];\n        const int q = order[N - 1 - pair];\n        const float c = cosine[pair], s = sine[pair];\n        float x = a[p * N + column], y = a[q * N + column];\n        a[p * N + column] = fmaf(-s, y, c * x);\n        a[q * N + column] = fmaf( s, x, c * y);\n        x = q_workspace[vector_base + (long long)column * N + p];\n        y = q_workspace[vector_base + (long long)column * N + q];\n        q_workspace[vector_base + (long long)column * N + p]\n            = fmaf(-s, y, c * x);\n        q_workspace[vector_base + (long long)column * N + q]\n            = fmaf( s, x, c * y);\n      }\n      __syncthreads();\n      if (tid < N) {\n        if (tid == 0) next_order[tid] = order[tid];\n        else if (tid == 1) next_order[tid] = order[N - 1];\n        else next_order[tid] = order[tid - 1];\n      }\n      __syncthreads();\n      if (tid < N) order[tid] = next_order[tid];\n      __syncthreads();\n    }\n  }\n\n  if (tid == 0) {\n    for (int index = 0; index < N; ++index) sorted[index] = index;\n    for (int index = 1; index < N; ++index) {\n      const int item = sorted[index];\n      const float value = a[item * N + item];\n      int position = index;\n      while (position > 0\n          && a[sorted[position - 1] * N + sorted[position - 1]] > value) {\n        sorted[position] = sorted[position - 1];\n        --position;\n      }\n      sorted[position] = item;\n    }\n  }\n  __syncthreads();\n  if (tid < N)\n    values[value_base + tid]\n        = a[sorted[tid] * N + sorted[tid]] * matrix_scale;\n  for (int index = tid; index < N * N; index += blockDim.x) {\n    const int row = index / N;\n    const int column = index - row * N;\n    vectors[vector_base + index]\n        = q_workspace[vector_base + (long long)row * N + sorted[column]];\n  }\n}\n'


@memo(maxsize=1)
def _e1630_n176_jacobi_kernel():
    source = _E1630_N176_JACOBI_SOURCE
    signature = '    int batch) {'
    replacement = '    int batch,\n    const int* __restrict__ flags) {'
    if source.count(signature) != 1:
        raise RuntimeError('E2775 Jacobi signature changed')
    source = source.replace(signature, replacement, 1)
    decision_begin = source.index('  if (tid == 0) {\n    bool safe = true;')
    decision = '  __syncthreads();\n  if (!unsafe) {'
    decision_end = source.index(decision, decision_begin)
    repair_decision = '''  if (tid == 0) unsafe = flags[matrix];
  __syncthreads();
  if (!unsafe) {'''
    source = (
        source[:decision_begin] + repair_decision
        + source[decision_end + len(decision):]
    )
    return CUDAKernel(
        _fast_nvrtc_compile(source, _E1630_N176_JACOBI_NAME),
        _E1630_N176_JACOBI_NAME,
    )


@torch.no_grad()
def _e185_guarded_n176_eigh(data: torch.Tensor):
    batch = data.shape[0]
    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device, dtype=torch.float32)
    saved = torch.empty_like(data)
    diagonal = torch.empty_like(values)
    off_diagonal = torch.empty_like(values)
    scales = torch.empty((batch,), device=data.device)
    timers = torch.empty((batch, 5), device=data.device, dtype=torch.int64)
    flags = torch.empty((batch,), device=data.device, dtype=torch.int32)
    panel_total = (176 - 2 + 31) // 32
    triangular = torch.empty((batch, panel_total, 32, 32), device=data.device, dtype=torch.float32)
    _e1630_reduce176_kernel().launch(
        (batch, 1, 1),
        (768, 1, 1),
        (data, saved, diagonal, off_diagonal, scales, timers),
        shared_mem=_E185_N176_BLOCK4_SHARED_BYTES,
    )
    _e1762_solve176_pdl_kernel(22, True).launch(
        (batch * 2, 1, 1),
        (256, 1, 1),
        (saved, diagonal, off_diagonal, vectors, values, timers, flags),
        shared_mem=_E148_SOLVE176_SHARED_BYTES,
    )
    _householder_compact_t16_kernel[batch, panel_total](
        saved,
        triangular,
        176,
        panel_total,
        panel_width=32,
        block_rows=32,
        num_warps=4,
        num_stages=2,
        launch_pdl=True,
    )
    workspace = torch.empty_like(vectors)
    _e1630_n176_jacobi_kernel().launch(
        (batch, 1, 1),
        (256, 1, 1),
        (diagonal, off_diagonal, vectors, values, workspace, scales, batch, flags),
        shared_mem=176 * 176 * 4,
    )
    vectors = _e1762_tensor_wy_apply_saved_(
        vectors, saved, triangular, block_cols=32
    )
    return vectors, values


@memo(maxsize=1)
def _small_n96_kernel():
    source = _paired_packed_update_source(_N96_PACKED_TILED_SOURCE, wide=False).replace(
        'step < 27', 'step < 18'
    )
    wy_begin = source.index('  // Apply normalized reflectors in reverse blocks of WY_BLOCK.')
    direct_store = '  // Sturm bisection already emits ascending columns.\n  for (int index = tid; index < N * N; index += blockDim.x) {\n    const int row = index / N;\n    const int column = index - row * N;\n    output_q[(matrix_id * N + row) * N + column] = q[row * N + column];\n  }\n  if (tid == 0) timers[matrix_id * 5 + 4] = clock64();\n}\n'
    source = source[:wy_begin] + direct_store
    name = 'e114_tridiagonal96_tensor_wy'
    source = source.replace('tridiagonal96_packed_tiled_singlecta', name)
    image = _fast_nvrtc_compile(source, name)
    return CUDAKernel(image, name)


@torch.no_grad()
def _small_n96_eigh(data: torch.Tensor):
    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device, dtype=torch.float32)
    saved_reflectors = torch.empty_like(data)
    timers = torch.empty((data.shape[0], 5), device=data.device, dtype=torch.int64)
    _small_n96_kernel().launch(
        (data.shape[0], 1, 1),
        (256, 1, 1),
        (data, vectors, values, saved_reflectors, timers, 2e-07),
        shared_mem=_N96_SHARED_BYTES,
    )
    return _tensor_wy_backtransform_saved_(vectors, saved_reflectors), values


_E204_RANKDEF_N96_REDUCE_NAME = 'e3038_rankdef_n96_reduce_b4_t128_g1'
_E204_RANKDEF_N96_REDUCE_SHARED = (96 * 97 // 2 + 2 * 4 * 96 + 96 + 32 + 2 * 4) * 4


@memo(maxsize=1)
def _e204_rankdef_n96_reduce_kernel():
    source = (
        _E185_N176_BLOCK4_REDUCE_SOURCE.replace(
            'constexpr int N=176,TRI=N*(N+1)/2,B=4;', 'constexpr int N=96,TRI=N*(N+1)/2,B=4;'
        )
        .replace(_E185_N176_BLOCK4_REDUCE_NAME, _E204_RANKDEF_N96_REDUCE_NAME)
        .replace('__launch_bounds__(768,1)', '__launch_bounds__(128,1)')
        .replace('total=tid<24?scratch[tid]:0.f', 'total=tid<4?scratch[tid]:0.f')
        .replace('constexpr int G=4;', 'constexpr int G=1;')
        .replace('constexpr int PAIRS=16,ROWS=48;', 'constexpr int PAIRS=4,ROWS=32;')
    )
    return CUDAKernel(
        _fast_nvrtc_compile(source, _E204_RANKDEF_N96_REDUCE_NAME), _E204_RANKDEF_N96_REDUCE_NAME
    )


@torch.no_grad()
def _e204_rankdef_n96_eigh(data: torch.Tensor):
    batch = data.shape[0]
    saved = torch.empty_like(data)
    diagonal = torch.empty(data.shape[:-1], device=data.device)
    off_diagonal = torch.empty_like(diagonal)
    vectors = torch.empty_like(data)
    values = torch.empty_like(diagonal)
    workspace = torch.empty_like(data)
    timers = torch.empty((batch, 5), device=data.device, dtype=torch.int64)
    _e204_rankdef_n96_reduce_kernel().launch(
        (batch, 1, 1),
        (128, 1, 1),
        (data, saved, diagonal, off_diagonal, timers),
        shared_mem=_E204_RANKDEF_N96_REDUCE_SHARED,
    )
    _e1778_n96_solve_pdl_kernel().launch(
        (batch, 1, 1), (96, 1, 1), (diagonal, off_diagonal, vectors, values, workspace)
    )
    panel_total = (96 - 2 + 31) // 32
    triangular = torch.empty((batch, panel_total, 32, 32), device=data.device, dtype=data.dtype)
    _householder_compact_t16_kernel[batch, panel_total](
        saved,
        triangular,
        96,
        panel_total,
        panel_width=32,
        block_rows=32,
        num_warps=1,
        num_stages=2,
        launch_pdl=True,
    )
    _e1284_n96_mgs_kernel().launch(
        (batch, 1, 1), (384, 1, 1), (vectors, values, batch), shared_mem=_E1284_N96_MGS_SHARED_BYTES
    )
    return (
        _e1762_tensor_wy_apply_saved_(
            vectors, saved, triangular, block_cols=128
        ),
        values,
    )


@memo(maxsize=1)
def _small_n128_kernel():
    source = _N128_PACKED_TILED_SOURCE.replace('step < 27', 'step < 18')
    scalar_matvec = '      if (tid < length) {\n        const int row = begin + tid;\n        float product = 0.0f;\n        // Only the lower active triangle is current.  Reflect it on load.\n        for (int j = 0; j <= tid; ++j)\n          product += a[row * (row + 1) / 2 + begin + j] * v[j];\n        for (int j = tid + 1; j < length; ++j)\n          product += a[(begin + j) * (begin + j + 1) / 2 + row] * v[j];\n        w[tid] = product;\n      }\n      __syncthreads();'
    pair_matvec = '      // Adjacent lanes share one row of A*v.  This halves\n      // the longest FMA dependency chain while retaining all 256 threads.\n      const int matvec_row = tid >> 1;\n      const int matvec_lane = tid & 1;\n      float product = 0.0f;\n      if (matvec_row < length) {\n        const int row = begin + matvec_row;\n        for (int j = matvec_lane; j <= matvec_row; j += 2)\n          product += a[row * (row + 1) / 2 + begin + j] * v[j];\n        for (int j = matvec_row + 1 + matvec_lane; j < length; j += 2)\n          product += a[(begin + j) * (begin + j + 1) / 2 + row] * v[j];\n      }\n      product += __shfl_xor_sync(0xffffffff, product, 1);\n      if (matvec_row < length && matvec_lane == 0)\n        w[matvec_row] = product;\n      __syncthreads();'
    if source.count(scalar_matvec) != 1:
        raise RuntimeError('n128 packed matvec template changed')
    source = source.replace(scalar_matvec, pair_matvec)
    wy_begin = source.index('  // Apply normalized reflectors in reverse blocks of WY_BLOCK.')
    direct_store = '  // Sturm bisection already emits ascending columns.\n  for (int index = tid; index < N * N; index += blockDim.x) {\n    const int row = index / N;\n    const int column = index - row * N;\n    output_q[(matrix_id * N + row) * N + column] = q[row * N + column];\n  }\n  if (tid == 0) timers[matrix_id * 5 + 4] = clock64();\n}\n'
    source = source[:wy_begin] + direct_store
    name = 'e113_tridiagonal128_tensor_wy'
    source = source.replace('tridiagonal128_packed_tiled_singlecta', name)
    image = _fast_nvrtc_compile(source, name)
    return CUDAKernel(image, name)


@torch.no_grad()
def _small_n128_eigh(data: torch.Tensor):
    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device, dtype=torch.float32)
    saved_reflectors = torch.empty_like(data)
    timers = torch.empty((data.shape[0], 5), device=data.device, dtype=torch.int64)
    _small_n128_kernel().launch(
        (data.shape[0], 1, 1),
        (256, 1, 1),
        (data, vectors, values, saved_reflectors, timers, 2e-07),
        shared_mem=_N128_SHARED_BYTES,
    )
    return _tensor_wy_backtransform_saved_(vectors, saved_reflectors), values


_E196_N128_REDUCE_NAME = 'e3036_lapack_n128_reduce_b4_t128'
_E196_N128_REDUCE_SHARED_BYTES = (128 * 129 // 2 + 2 * 4 * 128 + 128 + 32 + 2 * 4) * 4


@memo(maxsize=1)
def _e196_lapack_n128_reduce_kernel():
    source = (
        _E185_N176_BLOCK4_REDUCE_SOURCE.replace(
            'constexpr int N=176,TRI=N*(N+1)/2,B=4;', 'constexpr int N=128,TRI=N*(N+1)/2,B=4;'
        )
        .replace(_E185_N176_BLOCK4_REDUCE_NAME, _E196_N128_REDUCE_NAME)
        .replace('__launch_bounds__(768,1)', '__launch_bounds__(128,1)')
        .replace('total=tid<24?scratch[tid]:0.f', 'total=tid<4?scratch[tid]:0.f')
        .replace('constexpr int G=4;', 'constexpr int G=1;')
        .replace('constexpr int PAIRS=16,ROWS=48;', 'constexpr int PAIRS=4,ROWS=32;')
    )
    entry = ' int mid=blockIdx.x,tid=threadIdx.x,warp=tid>>5,lane=tid&31;'
    if source.count(entry) != 1:
        raise RuntimeError('n128 reducer entry template changed')
    clock_start = ' if(tid==0)timers[mid*5]=clock64();'
    if source.count(clock_start) != 1:
        raise RuntimeError('n128 reducer start timer changed')
    source = source.replace(clock_start, '', 1)
    source = source.replace(
        entry,
        entry
        + '\n if(tid==0){\n'
        + '  timers[mid]=0ULL;\n'
        + '  __threadfence();\n'
        + '  asm volatile("griddepcontrol.launch_dependents;":::);\n'
        + ' }',
        1,
    )
    tail = '  timers[mid*5+1]=clock64();\n }\n}'
    tail_ready = ' }\n __threadfence();\n __syncthreads();\n if(tid==0) timers[mid]=1ULL;\n}'
    if source.count(tail) != 1:
        raise RuntimeError('n128 reducer tail template changed')
    source = source.replace(tail, tail_ready, 1)
    return CUDAKernel(_fast_nvrtc_compile(source, _E196_N128_REDUCE_NAME), _E196_N128_REDUCE_NAME)


_E1282_N128_SOLVE_NAME = 'e1282_n128_twisted18_mb12'
_E1776_N128_SOLVE_PDL_NAME = 'e1776_n128_twisted18_pdl_wy'
_E1282_N128_MGS_NAME = 'e1282_n128_adjacent_two_color_mgs'


def _e2333_small_leaf_coarse_sturm(source: str, n: int, levels: int):
    source = source.replace(
        '    __shared__ float bounds[2];\n',
        '    __shared__ float bounds[2];\n'
        f'    __shared__ int coarse_counts[{n}];\n',
        1,
    )
    old_bisection = '''    float lower = bounds[0];
    float upper = bounds[1];
    #pragma unroll 1
    for (int step = 0; step < 18; ++step) {'''
    coarse_bisection = f'''    const float global_lower = bounds[0];
    const float global_upper = bounds[1];
    const float coarse_step =
        (global_upper - global_lower) * (1.0f / {n + 1}.0f);
    const float coarse_shift =
        global_lower + (eigen + 1) * coarse_step;
    float coarse_pivot = diagonal[0] - coarse_shift;
    int coarse_count = coarse_pivot < 0.0f;
    #pragma unroll 1
    for (int row = 1; row < N; ++row) {{
        if (fabsf(coarse_pivot) < 1.0e-12f)
            coarse_pivot = copysignf(
                1.0e-12f, coarse_pivot == 0.0f ? -1.0f : coarse_pivot);
        coarse_pivot = diagonal[row] - coarse_shift
            - off[row - 1] * off[row - 1] / coarse_pivot;
        coarse_count += coarse_pivot < 0.0f;
    }}
    coarse_counts[eigen] = coarse_count;
    __syncthreads();
    int low_probe = -1;
    int high_probe = {n};
    #pragma unroll
    for (int level = 0; level < {levels}; ++level) {{
        if (high_probe - low_probe > 1) {{
            const int middle = (low_probe + high_probe) >> 1;
            if (coarse_counts[middle] <= eigen) low_probe = middle;
            else high_probe = middle;
        }}
    }}
    float lower = low_probe < 0 ? global_lower
        : global_lower + (low_probe + 1) * coarse_step;
    float upper = high_probe >= {n} ? global_upper
        : global_lower + (high_probe + 1) * coarse_step;
    #pragma unroll 1
    for (int step = 0; step < 11; ++step) {{'''
    if source.count(old_bisection) != 1:
        raise RuntimeError('E2333 small-leaf coarse Sturm anchor changed')
    return source.replace(old_bisection, coarse_bisection, 1)


def _e1282_n128_solve_source(min_blocks: int = 16):
    source = (
        _TRIDIAG_TWISTED512_SOURCE.replace('constexpr int N = 512;', 'constexpr int N = 128;', 1)
        .replace('__launch_bounds__(512, 1)', f'__launch_bounds__(128, {min_blocks})', 1)
        .replace('tridiag_twisted512', _E1282_N128_SOLVE_NAME, 1)
        .replace(
            'for (int step = 0; step < 30; ++step)', 'for (int step = 0; step < 18; ++step)', 1
        )
    )
    signature = '    const float* __restrict__ matrix,\n    float* __restrict__ vectors,\n    float* __restrict__ values,\n    float* __restrict__ left_workspace) {'
    replacement = '    const float* __restrict__ diagonal_input,\n    const float* __restrict__ off_input,\n    float* __restrict__ vectors,\n    float* __restrict__ values,\n    float* __restrict__ left_workspace,\n    const unsigned long long* __restrict__ timers) {'
    if source.count(signature) != 1:
        raise RuntimeError('n128 split solve signature changed')
    source = source.replace(signature, replacement, 1)
    header = '    const int batch = blockIdx.x;\n    const int eigen = threadIdx.x;\n    const long long mb = (long long)batch * N * N;\n    __shared__ float diagonal[N];\n    __shared__ float off[N];\n    __shared__ float bounds[2];\n    diagonal[eigen] = matrix[mb + (long long)eigen * N + eigen];\n    off[eigen] = eigen + 1 < N\n        ? matrix[mb + (long long)(eigen + 1) * N + eigen] : 0.0f;\n    __syncthreads();'
    new_header = '    const int batch = blockIdx.x;\n    const int eigen = threadIdx.x;\n    if (eigen == 0) {\n        volatile const unsigned long long* ready = timers + batch;\n        while (*ready == 0ULL) __nanosleep(64);\n    }\n    __syncthreads();\n    const long long mb = (long long)batch * N * N;\n    __shared__ float diagonal[N];\n    __shared__ float off[N];\n    __shared__ float off_squared[N];\n    __shared__ float bounds[2];\n    diagonal[eigen] = diagonal_input[(long long)batch * N + eigen];\n    off[eigen] = off_input[(long long)batch * N + eigen];\n    off_squared[eigen] = off[eigen] * off[eigen];\n    __syncthreads();'
    if source.count(header) != 1:
        raise RuntimeError('n128 split solve input changed')
    source = source.replace(header, new_header, 1)
    for old, new in (
        ('off[row - 1] * off[row - 1]', 'off_squared[row - 1]'),
        ('off[0] * off[0]', 'off_squared[0]'),
        ('off[row] * off[row]', 'off_squared[row]'),
    ):
        if source.count(old) == 0:
            raise RuntimeError(f'n128 off-square expression changed: {old}')
        source = source.replace(old, new)
    old_ldl = '''    // Forward and backward LDL diagonals, laid out [row,eigen] so a warp's
    // stores are coalesced despite every thread owning one recurrence.
    const long long wb = (long long)batch * N * N;
    float pivot = diagonal[0] - lambda;
    if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);
    left_workspace[wb + eigen] = pivot;
    for (int row = 1; row < N; ++row) {
        const float previous = left_workspace[wb + (long long)(row - 1) * N + eigen];
        pivot = diagonal[row] - lambda
            - off_squared[row - 1] / previous;
        if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);
        left_workspace[wb + (long long)row * N + eigen] = pivot;
    }
    pivot = diagonal[N - 1] - lambda;
    if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);
    vectors[mb + (long long)(N - 1) * N + eigen] = pivot;
    for (int row = N - 2; row >= 0; --row) {
        const float next = vectors[mb + (long long)(row + 1) * N + eigen];
        pivot = diagonal[row] - lambda - off_squared[row] / next;
        if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);
        vectors[mb + (long long)row * N + eigen] = pivot;
    }
'''
    new_ldl = '''    // Advance the independent forward/backward LDL chains together so
    // division latency is hidden and each preceding pivot stays in a register.
    const long long wb = (long long)batch * N * N;
    float left_pivot = diagonal[0] - lambda;
    float right_pivot = diagonal[N - 1] - lambda;
    if (fabsf(left_pivot) < 1.0e-10f)
        left_pivot = copysignf(1.0e-10f, left_pivot);
    if (fabsf(right_pivot) < 1.0e-10f)
        right_pivot = copysignf(1.0e-10f, right_pivot);
    left_workspace[wb + eigen] = left_pivot;
    vectors[mb + (long long)(N - 1) * N + eigen] = right_pivot;
    #pragma unroll 1
    for (int step = 1; step < N; ++step) {
        const int left_row = step;
        const int right_row = N - 1 - step;
        left_pivot = diagonal[left_row] - lambda
            - off_squared[left_row - 1] / left_pivot;
        right_pivot = diagonal[right_row] - lambda
            - off_squared[right_row] / right_pivot;
        if (fabsf(left_pivot) < 1.0e-10f)
            left_pivot = copysignf(1.0e-10f, left_pivot);
        if (fabsf(right_pivot) < 1.0e-10f)
            right_pivot = copysignf(1.0e-10f, right_pivot);
        left_workspace[wb + (long long)left_row * N + eigen] = left_pivot;
        vectors[mb + (long long)right_row * N + eigen] = right_pivot;
    }
'''
    if source.count(old_ldl) != 1:
        raise RuntimeError('n128 forward/backward LDL block changed')
    source = source.replace(old_ldl, new_ldl, 1)
    gamma_scan = '''    for (int row = 1; row < N; ++row) {
        float gamma ='''
    sparse_gamma_scan = '''    // Either parity is a valid twisted-factorization origin in exact
    // arithmetic.  Sampling one parity halves the division-heavy stability
    // scan; the outer residual/orthogonality certificates retain ownership of
    // unusual recurrences and their existing repair paths.
    for (int row = 1; row < N; row += 2) {
        float gamma ='''
    if source.count(gamma_scan) != 1:
        raise RuntimeError('n128 gamma scan anchor changed')
    return source.replace(gamma_scan, sparse_gamma_scan, 1)


@memo(maxsize=2)
def _e1776_n128_solve_pdl_kernel(min_blocks: int = 16):
    name = f'{_E1776_N128_SOLVE_PDL_NAME}_mb{min_blocks}'
    source = _e2333_small_leaf_coarse_sturm(
        _e1282_n128_solve_source(min_blocks), 128, 8
    ).replace(_E1282_N128_SOLVE_NAME, name, 1)
    ready = '    diagonal[eigen] = diagonal_input[(long long)batch * N + eigen];\n    off[eigen] = off_input[(long long)batch * N + eigen];\n    off_squared[eigen] = off[eigen] * off[eigen];\n    __syncthreads();'
    signal = (
        ready
        + '\n    if (eigen == 0)\n        asm volatile("griddepcontrol.launch_dependents;" :::);'
    )
    if source.count(ready) != 1:
        raise RuntimeError('n128 PDL post-ready template changed')
    source = source.replace(ready, signal, 1)
    return CUDAKernel(
        _fast_nvrtc_compile(source, name), name
    )


_E2984_N128_SOLVE_MGS_NAME = 'e2984_n128_twisted18_mb8_pdl_fused_mgs'


@memo(maxsize=1)
def _e2984_n128_solve_mgs_kernel():
    source = _e2333_small_leaf_coarse_sturm(
        _e1282_n128_solve_source(8), 128, 8
    ).replace(_E1282_N128_SOLVE_NAME, _E2984_N128_SOLVE_MGS_NAME, 1)
    ready = '''    diagonal[eigen] = diagonal_input[(long long)batch * N + eigen];
    off[eigen] = off_input[(long long)batch * N + eigen];
    off_squared[eigen] = off[eigen] * off[eigen];
    __syncthreads();'''
    signal = ready + '''
    if (eigen == 0)
        asm volatile("griddepcontrol.launch_dependents;" :::);'''
    if source.count(ready) != 1:
        raise RuntimeError('n128 fused solve/MGS PDL anchor changed')
    source = source.replace(ready, signal, 1)
    tail = '''    for (int row = 0; row < N; ++row)
        vectors[mb + (long long)row * N + eigen] *= inverse;
}'''
    fused_tail = '''    for (int row = 0; row < N; ++row)
        vectors[mb + (long long)row * N + eigen] *= inverse;
    __syncthreads();
    const int warp = eigen >> 5;
    const int lane = eigen & 31;
    #pragma unroll
    for (int parity = 0; parity < 2; ++parity) {
        for (int column = 1 + parity + 2 * warp;
             column < N; column += 8) {
            const float gap = values[(long long)batch * N + column]
                - values[(long long)batch * N + column - 1];
            if (gap < 5.0e-3f) {
                float dot = 0.0f;
                #pragma unroll
                for (int row = lane; row < N; row += 32)
                    dot = fmaf(
                        vectors[mb + (long long)row * N + column - 1],
                        vectors[mb + (long long)row * N + column], dot);
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1)
                    dot += __shfl_down_sync(0xffffffffu, dot, offset);
                dot = __shfl_sync(0xffffffffu, dot, 0);
                const float repair_inverse = rsqrtf(
                    fmaxf(1.0f - dot * dot, 1.0e-12f));
                #pragma unroll
                for (int row = lane; row < N; row += 32)
                    vectors[mb + (long long)row * N + column] =
                        (vectors[mb + (long long)row * N + column]
                         - dot * vectors[mb + (long long)row * N + column - 1])
                        * repair_inverse;
            }
        }
        __syncthreads();
    }
}'''
    if source.count(tail) != 1:
        raise RuntimeError('n128 fused solve/MGS tail changed')
    source = source.replace(tail, fused_tail, 1)
    return CUDAKernel(
        _fast_nvrtc_compile(source, _E2984_N128_SOLVE_MGS_NAME),
        _E2984_N128_SOLVE_MGS_NAME,
    )


_E1282_N128_MGS_SOURCE = '\n#include <cuda_runtime.h>\nextern "C" __global__ __launch_bounds__(256,3)\nvoid e1282_n128_adjacent_two_color_mgs(\n float*__restrict__ q,const float*__restrict__ values,int batch){\n constexpr int N=128,PITCH=129;\n int matrix=blockIdx.x;if(matrix>=batch)return;\n int tid=threadIdx.x,warp=tid>>5,lane=tid&31;\n float*global_q=q+(long long)matrix*N*N;\n const float*local_l=values+(long long)matrix*N;\n extern __shared__ float local_q[];\n for(int index=tid;index<N*N;index+=256){\n  int row=index/N,column=index-row*N;\n  local_q[row*PITCH+column]=global_q[index];\n }\n __syncthreads();\n #pragma unroll\n for(int parity=0;parity<2;++parity){\n  for(int column=1+parity+2*warp;column<N;column+=16){\n   float gap=local_l[column]-local_l[column-1];\n   if(gap<5.0e-3f){\n    float dot=0.f;\n    #pragma unroll\n    for(int row=lane;row<N;row+=32)\n     dot=fmaf(local_q[row*PITCH+column-1],local_q[row*PITCH+column],dot);\n    #pragma unroll\n    for(int offset=16;offset>0;offset>>=1)\n     dot+=__shfl_down_sync(0xffffffffu,dot,offset);\n    dot=__shfl_sync(0xffffffffu,dot,0);\n    float inverse=rsqrtf(fmaxf(1.f-dot*dot,1.0e-12f));\n    #pragma unroll\n    for(int row=lane;row<N;row+=32)\n     local_q[row*PITCH+column]=(local_q[row*PITCH+column]\n      -dot*local_q[row*PITCH+column-1])*inverse;\n   }\n  }\n  __syncthreads();\n }\n for(int index=tid;index<N*N;index+=256){\n  int row=index/N,column=index-row*N;\n  global_q[index]=local_q[row*PITCH+column];\n }\n}\n'
_E1282_N128_MGS_SHARED_BYTES = 128 * 129 * 4
_E3039_N128_MGS_NAME = 'e3039_n128_mgs_t512'


@memo(maxsize=1)
def _e1282_n128_mgs_kernel():
    source = (
        _E1282_N128_MGS_SOURCE
        .replace(_E1282_N128_MGS_NAME, _E3039_N128_MGS_NAME, 1)
        .replace('__launch_bounds__(256,3)', '__launch_bounds__(512,3)', 1)
        .replace('index+=256', 'index+=512')
        .replace('column+=16', 'column+=32', 1)
    )
    return CUDAKernel(
        _fast_nvrtc_compile(source, _E3039_N128_MGS_NAME), _E3039_N128_MGS_NAME
    )


_E1284_N96_SOLVE_NAME = 'e1284_n96_twisted18_mb12'
_E1778_N96_SOLVE_PDL_NAME = 'e1778_n96_twisted18_pdl_wy'
_E1284_N96_MGS_NAME = 'e1284_n96_adjacent_two_color_mgs'
_E3043_N96_MGS_NAME = 'e3043_n96_mgs_t384'


def _e1284_n96_solve_source():
    source = (
        _TRIDIAG_TWISTED512_SOURCE.replace('constexpr int N = 512;', 'constexpr int N = 96;', 1)
        .replace('__launch_bounds__(512, 1)', '__launch_bounds__(96, 12)', 1)
        .replace('tridiag_twisted512', _E1284_N96_SOLVE_NAME, 1)
        .replace(
            'for (int step = 0; step < 30; ++step)', 'for (int step = 0; step < 18; ++step)', 1
        )
    )
    signature = '    const float* __restrict__ matrix,\n    float* __restrict__ vectors,\n    float* __restrict__ values,\n    float* __restrict__ left_workspace) {'
    replacement = '    const float* __restrict__ diagonal_input,\n    const float* __restrict__ off_input,\n    float* __restrict__ vectors,\n    float* __restrict__ values,\n    float* __restrict__ left_workspace) {'
    if source.count(signature) != 1:
        raise RuntimeError('n96 split solve signature changed')
    source = source.replace(signature, replacement, 1)
    header = '    const int batch = blockIdx.x;\n    const int eigen = threadIdx.x;\n    const long long mb = (long long)batch * N * N;\n    __shared__ float diagonal[N];\n    __shared__ float off[N];\n    __shared__ float bounds[2];\n    diagonal[eigen] = matrix[mb + (long long)eigen * N + eigen];\n    off[eigen] = eigen + 1 < N\n        ? matrix[mb + (long long)(eigen + 1) * N + eigen] : 0.0f;\n    __syncthreads();'
    new_header = '    const int batch = blockIdx.x;\n    const int eigen = threadIdx.x;\n    const long long mb = (long long)batch * N * N;\n    __shared__ float diagonal[N];\n    __shared__ float off[N];\n    __shared__ float bounds[2];\n    diagonal[eigen] = diagonal_input[(long long)batch * N + eigen];\n    off[eigen] = off_input[(long long)batch * N + eigen];\n    __syncthreads();'
    if source.count(header) != 1:
        raise RuntimeError('n96 split solve input changed')
    return source.replace(header, new_header, 1)


@memo(maxsize=1)
def _e1778_n96_solve_pdl_kernel():
    source = _e2333_small_leaf_coarse_sturm(
        _e1284_n96_solve_source(), 96, 7
    ).replace(_E1284_N96_SOLVE_NAME, _E1778_N96_SOLVE_PDL_NAME, 1)
    anchor = '    const int batch = blockIdx.x;\n    const int eigen = threadIdx.x;'
    replacement = '    const int batch = blockIdx.x;\n    if (threadIdx.x == 0)\n        asm volatile("griddepcontrol.launch_dependents;" :::);\n    const int eigen = threadIdx.x;'
    if source.count(anchor) != 1:
        raise RuntimeError('n96 PDL solve entry changed')
    source = source.replace(anchor, replacement, 1)
    return CUDAKernel(
        _fast_nvrtc_compile(source, _E1778_N96_SOLVE_PDL_NAME), _E1778_N96_SOLVE_PDL_NAME
    )


@memo(maxsize=1)
def _e1284_n96_mgs_kernel():
    source = (
        _E1282_N128_MGS_SOURCE.replace(_E1282_N128_MGS_NAME, _E1284_N96_MGS_NAME, 1)
        .replace('__launch_bounds__(256,3)', '__launch_bounds__(256,5)', 1)
        .replace('constexpr int N=128,PITCH=129;', 'constexpr int N=96,PITCH=97;', 1)
        .replace(_E1284_N96_MGS_NAME, _E3043_N96_MGS_NAME, 1)
        .replace('__launch_bounds__(256,5)', '__launch_bounds__(384,5)', 1)
        .replace('index+=256', 'index+=384')
        .replace('column+=16', 'column+=24', 1)
    )
    return CUDAKernel(_fast_nvrtc_compile(source, _E3043_N96_MGS_NAME), _E3043_N96_MGS_NAME)


_E1284_N96_MGS_SHARED_BYTES = 96 * 97 * 4


@torch.no_grad()
def _e196_lapack_n128_leaf_eigh(
    data: torch.Tensor,
    *,
    fuse_mgs: bool = False,
    compact_t_tf32: bool = False,
):
    batch = data.shape[0]
    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device, dtype=torch.float32)
    saved_reflectors = torch.empty_like(data)
    diagonal = torch.empty_like(values)
    off_diagonal = torch.empty_like(values)
    workspace = torch.empty_like(data)
    timers = torch.empty((batch,), device=data.device, dtype=torch.int64)
    _e196_lapack_n128_reduce_kernel().launch(
        (batch, 1, 1),
        (128, 1, 1),
        (data, saved_reflectors, diagonal, off_diagonal, timers),
        shared_mem=_E196_N128_REDUCE_SHARED_BYTES,
    )
    # The five batch-640 dense leaves are latency-bound and benefit from a
    # lower occupancy constraint; the batch-2560 LAPACK leaf needs maximum
    # resident blocks.  Both kernels execute the same arithmetic.
    solve_min_blocks = 8 if batch <= 640 else 16
    solve_kernel = (
        _e2984_n128_solve_mgs_kernel()
        if fuse_mgs and batch <= 640
        else _e1776_n128_solve_pdl_kernel(solve_min_blocks)
    )
    solve_kernel.launch_pdl(
        (batch, 1, 1), (128, 1, 1), (diagonal, off_diagonal, vectors, values, workspace, timers)
    )
    panel_total = (128 - 2 + 31) // 32
    triangular = torch.empty((batch, panel_total, 32, 32), device=data.device, dtype=data.dtype)
    _householder_compact_t16_kernel[batch, panel_total](
        saved_reflectors,
        triangular,
        128,
        panel_total,
        panel_width=32,
        block_rows=32,
        use_tf32=compact_t_tf32,
        num_warps=1,
        num_stages=2,
        launch_pdl=True,
    )
    if not (fuse_mgs and batch <= 640):
        _e1282_n128_mgs_kernel().launch(
            (batch, 1, 1),
            (512, 1, 1),
            (vectors, values, batch),
            shared_mem=_E1282_N128_MGS_SHARED_BYTES,
        )
    return (
        _e1762_tensor_wy_apply_saved_(vectors, saved_reflectors, triangular, block_cols=128),
        values,
    )


_E187_MIXED_TRI24_SHARDS = 16
_E187_MIXED_TRI24_EIGEN_PER_SHARD = 512 // _E187_MIXED_TRI24_SHARDS
_E187_MIXED_TRI24_NAME = 'e677_mixed_tridiag_twisted512_s24_split16'
_E1782_MIXED_TRI24_SHARDS = 8
_E1782_MIXED_TRI24_EIGEN_PER_SHARD = 512 // _E1782_MIXED_TRI24_SHARDS
_E1782_MIXED_TRI24_PDL_NAME = 'e1782_mixed_tridiag_twisted512_s24_split8_pdl_wy'


@memo(maxsize=1)
def _e187_mixed_tridiag24_kernel():
    source = (
        _TRIDIAG_TWISTED512_SOURCE.replace(
            'for (int step = 0; step < 30; ++step)', 'for (int step = 0; step < 24; ++step)'
        )
        .replace(
            '__launch_bounds__(512, 1)',
            f"__launch_bounds__({_E187_MIXED_TRI24_EIGEN_PER_SHARD}, 1)",
        )
        .replace('tridiag_twisted512', _E187_MIXED_TRI24_NAME)
    )
    original = '    const int batch = blockIdx.x;\n    const int eigen = threadIdx.x;\n    const long long mb = (long long)batch * N * N;\n    __shared__ float diagonal[N];\n    __shared__ float off[N];\n    __shared__ float bounds[2];\n    diagonal[eigen] = matrix[mb + (long long)eigen * N + eigen];\n    off[eigen] = eigen + 1 < N\n        ? matrix[mb + (long long)(eigen + 1) * N + eigen] : 0.0f;\n    __syncthreads();\n\n    if (eigen == 0) {'
    split = f"""    constexpr int SHARDS = {_E187_MIXED_TRI24_SHARDS};
    constexpr int EIGEN_PER_SHARD = {_E187_MIXED_TRI24_EIGEN_PER_SHARD};
    const int batch = blockIdx.x / SHARDS;
    const int shard = blockIdx.x - batch * SHARDS;
    const int eigen = shard * EIGEN_PER_SHARD + threadIdx.x;
    const long long mb = (long long)batch * N * N;
    __shared__ float diagonal[N];
    __shared__ float off[N];
    __shared__ float bounds[2];
    for (int item = threadIdx.x; item < N; item += blockDim.x) {{
        diagonal[item] = matrix[mb + (long long)item * N + item];
        off[item] = item + 1 < N
            ? matrix[mb + (long long)(item + 1) * N + item] : 0.0f;
    }}
    __syncthreads();

    if (threadIdx.x == 0) {{"""
    if source.count(original) != 1:
        raise RuntimeError('E677 n512 tridiagonal split source anchor changed')
    source = source.replace(original, split, 1)
    return CUDAKernel(_fast_nvrtc_compile(source, _E187_MIXED_TRI24_NAME), _E187_MIXED_TRI24_NAME)


@memo(maxsize=1)
def _e1782_mixed_tridiag24_pdl_kernel():
    source = (
        _TRIDIAG_TWISTED512_SOURCE.replace(
            'for (int step = 0; step < 30; ++step)', 'for (int step = 0; step < 24; ++step)'
        )
        .replace(
            '__launch_bounds__(512, 1)',
            f"__launch_bounds__({_E1782_MIXED_TRI24_EIGEN_PER_SHARD}, 1)",
        )
        .replace('tridiag_twisted512', _E1782_MIXED_TRI24_PDL_NAME)
    )
    original = '    const int batch = blockIdx.x;\n    const int eigen = threadIdx.x;\n    const long long mb = (long long)batch * N * N;\n    __shared__ float diagonal[N];\n    __shared__ float off[N];\n    __shared__ float bounds[2];\n    diagonal[eigen] = matrix[mb + (long long)eigen * N + eigen];\n    off[eigen] = eigen + 1 < N\n        ? matrix[mb + (long long)(eigen + 1) * N + eigen] : 0.0f;\n    __syncthreads();\n\n    if (eigen == 0) {'
    split = f'''    constexpr int SHARDS = {_E1782_MIXED_TRI24_SHARDS};
    constexpr int EIGEN_PER_SHARD = {_E1782_MIXED_TRI24_EIGEN_PER_SHARD};
    const int batch = blockIdx.x / SHARDS;
    const int shard = blockIdx.x - batch * SHARDS;
    if (threadIdx.x == 0)
        asm volatile("griddepcontrol.launch_dependents;" :::);
    const int eigen = shard * EIGEN_PER_SHARD + threadIdx.x;
    const long long mb = (long long)batch * N * N;
    __shared__ float diagonal[N];
    __shared__ float off[N];
    __shared__ float bounds[2];
    for (int item = threadIdx.x; item < N; item += blockDim.x) {{
        diagonal[item] = matrix[mb + (long long)item * N + item];
        off[item] = item + 1 < N
            ? matrix[mb + (long long)(item + 1) * N + item] : 0.0f;
    }}
    __syncthreads();

    if (threadIdx.x == 0) {{'''
    if source.count(original) != 1:
        raise RuntimeError('E1782 n512 tridiagonal split source changed')
    source = source.replace(original, split, 1)
    source = source.replace(
        '    __shared__ float bounds[2];\n',
        '    __shared__ float bounds[2];\n'
        '    __shared__ int coarse_counts[EIGEN_PER_SHARD];\n',
        1,
    )
    old_bisection = '''    float lower = bounds[0];
    float upper = bounds[1];
    #pragma unroll 1
    for (int step = 0; step < 24; ++step) {'''
    coarse_bisection = '''    const float global_lower = bounds[0];
    const float global_upper = bounds[1];
    const float coarse_step =
        (global_upper - global_lower) * (1.0f / 65.0f);
    const float coarse_shift =
        global_lower + (threadIdx.x + 1) * coarse_step;
    float coarse_pivot = diagonal[0] - coarse_shift;
    int coarse_count = coarse_pivot < 0.0f;
    #pragma unroll 1
    for (int row = 1; row < N; ++row) {
        if (fabsf(coarse_pivot) < 1.0e-12f)
            coarse_pivot = copysignf(
                1.0e-12f, coarse_pivot == 0.0f ? -1.0f : coarse_pivot);
        coarse_pivot = diagonal[row] - coarse_shift
            - off[row - 1] * off[row - 1] / coarse_pivot;
        coarse_count += coarse_pivot < 0.0f;
    }
    coarse_counts[threadIdx.x] = coarse_count;
    __syncthreads();

    int low_probe = -1;
    int high_probe = EIGEN_PER_SHARD;
    #pragma unroll
    for (int level = 0; level < 7; ++level) {
        if (high_probe - low_probe > 1) {
            const int middle = (low_probe + high_probe) >> 1;
            if (coarse_counts[middle] <= eigen) low_probe = middle;
            else high_probe = middle;
        }
    }
    float lower = low_probe < 0 ? global_lower
        : global_lower + (low_probe + 1) * coarse_step;
    float upper = high_probe >= EIGEN_PER_SHARD ? global_upper
        : global_lower + (high_probe + 1) * coarse_step;
    #pragma unroll 1
    for (int step = 0; step < 18; ++step) {'''
    if source.count(old_bisection) != 1:
        raise RuntimeError('E2323 n512 coarse Sturm anchor changed')
    source = source.replace(old_bisection, coarse_bisection, 1)
    return CUDAKernel(
        _fast_nvrtc_compile(source, _E1782_MIXED_TRI24_PDL_NAME), _E1782_MIXED_TRI24_PDL_NAME
    )


@triton.jit
def _dense_guard_column_stats_kernel(
    matrix,
    vectors,
    aq,
    values,
    residual_energy,
    residual_l1,
    matrix_l1,
    n: tl.constexpr,
    block_cols: tl.constexpr,
):
    batch = tl.program_id(0)
    group = tl.program_id(1)
    rows = tl.arange(0, n)[:, None]
    column_ids = group * block_cols + tl.arange(0, block_cols)
    columns = column_ids[None, :]
    column_mask = column_ids < n
    mask = column_mask[None, :]
    offsets = batch * n * n + rows * n + columns
    q = tl.load(vectors + offsets, mask=mask, other=0.0).to(tl.float32)
    product = tl.load(aq + offsets, mask=mask, other=0.0).to(tl.float32)
    rayleigh = tl.sum(q * product, axis=0)
    residual = product - q * rayleigh[None, :]
    column_offsets = batch * n + column_ids
    tl.store(values + column_offsets, rayleigh, mask=column_mask)
    tl.store(
        residual_energy + column_offsets, tl.sum(residual * residual, axis=0), mask=column_mask
    )
    tl.store(residual_l1 + column_offsets, tl.sum(tl.abs(residual), axis=0), mask=column_mask)
    original = tl.load(matrix + offsets, mask=mask, other=0.0).to(tl.float32)
    tl.store(matrix_l1 + column_offsets, tl.sum(tl.abs(original), axis=0), mask=column_mask)


@triton.jit
def _dense_guard_reduce_kernel(
    residual_l1, matrix_l1, risk, threshold: tl.constexpr, n: tl.constexpr
):
    batch = tl.program_id(0)
    columns = tl.arange(0, n)
    residual = tl.load(residual_l1 + batch * n + columns)
    scale = tl.sum(tl.load(matrix_l1 + batch * n + columns), axis=0)
    score = tl.max(residual, axis=0) / tl.maximum(scale, 1e-30)
    tl.store(risk + batch, score > threshold)


@torch.no_grad()
def _dense_guard_statistics(
    data: torch.Tensor, vectors: torch.Tensor, aq: torch.Tensor, threshold: float
):
    batch, n, _ = data.shape
    values = torch.empty((batch, n), device=data.device, dtype=torch.float32)
    residual_energy = torch.empty_like(values)
    residual_l1 = torch.empty_like(values)
    matrix_l1 = torch.empty_like(values)
    block_cols = 8
    _dense_guard_column_stats_kernel[batch, triton.cdiv(n, block_cols)](
        data,
        vectors,
        aq,
        values,
        residual_energy,
        residual_l1,
        matrix_l1,
        n=n,
        block_cols=block_cols,
        num_warps=8,
        num_stages=1,
    )
    risk = torch.empty((batch,), device=data.device, dtype=torch.bool)
    _dense_guard_reduce_kernel[batch,](
        residual_l1, matrix_l1, risk, threshold=threshold, n=n, num_warps=8, num_stages=1
    )
    return values, residual_energy, torch.nonzero(risk, as_tuple=False).flatten()


@triton.jit
def _small_dense_classifier_kernel(matrix, flags, n: tl.constexpr, block_n: tl.constexpr):
    batch = tl.program_id(0)
    column = tl.arange(0, block_n)
    maximum = 0.0
    minimum = float('inf')
    maximum_off_diagonal = 0.0
    for sample in range(64):
        row = sample * (n - 1) // 63
        value = tl.load(matrix + batch * n * n + row * n + column, mask=column < n, other=0.0).to(
            tl.float32
        )
        energy = tl.sum(value * value, axis=0)
        diagonal_energy = tl.sum(tl.where(column == row, value * value, 0.0), axis=0)
        maximum = tl.maximum(maximum, energy)
        minimum = tl.minimum(minimum, energy)
        maximum_off_diagonal = tl.maximum(maximum_off_diagonal, energy - diagonal_energy)
    dynamic = maximum / tl.maximum(minimum, 1e-30)
    tl.store(
        flags + batch,
        (dynamic > 32.0) & (dynamic < 256.0) & (maximum_off_diagonal > 1e-20 * maximum),
    )


@torch.no_grad()
def _is_small_dense_cond1(data: torch.Tensor):
    flags = torch.empty((data.shape[0],), device=data.device, dtype=torch.bool)
    _small_dense_classifier_kernel[data.shape[0],](
        data,
        flags,
        n=data.shape[-1],
        block_n=triton.next_power_of_2(data.shape[-1]),
        num_warps=8,
        num_stages=1,
    )
    return bool(flags.all().item())


@triton.jit
def _large_dense_trace_frob_partials_kernel(
    matrix,
    partials,
    n: tl.constexpr,
    tiles: tl.constexpr,
    BLOCK: tl.constexpr,
):
    batch = tl.program_id(0)
    tile = tl.program_id(1)
    local = tl.arange(0, BLOCK)
    offsets = tile * BLOCK + local
    total = n * n
    mask = offsets < total
    values = tl.load(
        matrix + batch * total + offsets, mask=mask, other=0.0
    ).to(tl.float32)
    local_rows = local // n
    columns = local - local_rows * n
    row0 = tile * (BLOCK // n)
    row1 = row0 + 1
    energy0 = tl.sum(tl.where(local_rows == 0, values * values, 0.0), axis=0)
    energy1 = tl.sum(tl.where(local_rows == 1, values * values, 0.0), axis=0)
    diagonal_value0 = tl.sum(
        tl.where((local_rows == 0) & (columns == row0), values, 0.0),
        axis=0,
    )
    diagonal_value1 = tl.sum(
        tl.where((local_rows == 1) & (columns == row1), values, 0.0),
        axis=0,
    )
    sample0 = (row0 * 63 + n - 2) // (n - 1)
    sample1 = (row1 * 63 + n - 2) // (n - 1)
    sampled0 = row0 == sample0 * (n - 1) // 63
    sampled1 = row1 == sample1 * (n - 1) // 63
    sampled_maximum = tl.maximum(
        tl.where(sampled0, energy0, 0.0),
        tl.where(sampled1, energy1, 0.0),
    )
    sampled_minimum = tl.minimum(
        tl.where(sampled0, energy0, float('inf')),
        tl.where(sampled1, energy1, float('inf')),
    )
    sampled_off_diagonal = tl.maximum(
        tl.where(sampled0, energy0 - diagonal_value0 * diagonal_value0, 0.0),
        tl.where(sampled1, energy1 - diagonal_value1 * diagonal_value1, 0.0),
    )
    base = (batch * tiles + tile) * 5
    tl.store(partials + base, energy0 + energy1)
    tl.store(partials + base + 1, diagonal_value0 + diagonal_value1)
    tl.store(partials + base + 2, sampled_maximum)
    tl.store(partials + base + 3, sampled_minimum)
    tl.store(partials + base + 4, sampled_off_diagonal)


@triton.jit
def _large_dense_cond1_finish_kernel(
    partials,
    output,
    batch: tl.constexpr,
    tiles: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tile = tl.arange(0, BLOCK)
    mask = tile < tiles
    safe = 1
    for matrix in range(batch):
        base = (matrix * tiles + tile) * 5
        frobenius_squared = tl.sum(
            tl.load(partials + base, mask=mask, other=0.0), axis=0
        )
        trace = tl.sum(
            tl.load(partials + base + 1, mask=mask, other=0.0), axis=0
        )
        maximum = tl.max(
            tl.load(partials + base + 2, mask=mask, other=0.0), axis=0
        )
        minimum = tl.min(
            tl.load(partials + base + 3, mask=mask, other=float('inf')),
            axis=0,
        )
        maximum_off_diagonal = tl.max(
            tl.load(partials + base + 4, mask=mask, other=0.0), axis=0
        )
        dynamic = maximum / tl.maximum(minimum, 1e-30)
        sampled = (
            (dynamic > 32.0)
            & (dynamic < 256.0)
            & (maximum_off_diagonal > 1e-20 * maximum)
        )
        safe &= sampled & (
            tl.abs(trace) < 0.5 * tl.sqrt(tl.maximum(frobenius_squared, 1e-30))
        )
    tl.store(output, safe)


@torch.no_grad()
def _is_large_dense_cond1(data: torch.Tensor):
    batch, n, _ = data.shape
    block = 4096
    tiles = triton.cdiv(n * n, block)
    partials = torch.empty((batch, tiles, 5), device=data.device)
    _large_dense_trace_frob_partials_kernel[batch, tiles](
        data,
        partials,
        n=n,
        tiles=tiles,
        BLOCK=block,
        num_warps=8,
        num_stages=1,
    )
    output = torch.empty((), device=data.device, dtype=torch.bool)
    _large_dense_cond1_finish_kernel[1,](
        partials,
        output,
        batch=batch,
        tiles=tiles,
        BLOCK=triton.next_power_of_2(tiles),
        num_warps=8,
        num_stages=1,
    )
    return bool(output.item())


_E096_LANCZOS3_NAME = 'e096_n352_fused_lanczos3'
_E096_LANCZOS3_SOURCE = '\n#include <cuda_runtime.h>\n\nstatic __device__ __forceinline__ float e096_warp_sum(float value) {\n  value += __shfl_down_sync(0xffffffffu, value, 16);\n  value += __shfl_down_sync(0xffffffffu, value, 8);\n  value += __shfl_down_sync(0xffffffffu, value, 4);\n  value += __shfl_down_sync(0xffffffffu, value, 2);\n  value += __shfl_down_sync(0xffffffffu, value, 1);\n  return value;\n}\n\nextern "C" __global__ __launch_bounds__(512, 1)\nvoid e096_n352_fused_lanczos3(\n    const float* __restrict__ matrix,\n    float* __restrict__ median,\n    float* __restrict__ lower,\n    float* __restrict__ upper,\n    bool* __restrict__ dense_flags) {\n  constexpr int N = 352;\n  constexpr int WARPS = 16;\n  const int batch = blockIdx.x;\n  const int tid = threadIdx.x;\n  const int lane = tid & 31;\n  const int warp = tid >> 5;\n  const long long base = (long long)batch * N * N;\n  __shared__ float previous[N];\n  __shared__ float current[N];\n  __shared__ float product[N];\n  __shared__ float warp_partial[WARPS];\n  __shared__ float scalar;\n  __shared__ float diagonal[3];\n  __shared__ float off[2];\n  __shared__ float row_energy[N];\n  __shared__ float row_off[N];\n  __shared__ float warp_maximum[WARPS];\n  __shared__ float warp_minimum[WARPS];\n  __shared__ float warp_off[WARPS];\n\n  for (int row = tid; row < N; row += blockDim.x) {\n    previous[row] = 0.0f;\n    current[row] = 0.05330017908890261f;\n  }\n  __syncthreads();\n  float beta = 0.0f;\n\n  #pragma unroll\n  for (int step = 0; step < 3; ++step) {\n    for (int row = warp; row < N; row += WARPS) {\n      float value = 0.0f;\n      float energy = 0.0f;\n      float diagonal_energy = 0.0f;\n      for (int column = lane; column < N; column += 32) {\n        const float a = matrix[base + (long long)row * N + column];\n        value = fmaf(a, current[column], value);\n        if (step == 0) {\n          energy = fmaf(a, a, energy);\n          if (column == row) diagonal_energy = a * a;\n        }\n      }\n      value = e096_warp_sum(value);\n      if (step == 0) {\n        energy = e096_warp_sum(energy);\n        diagonal_energy = e096_warp_sum(diagonal_energy);\n      }\n      if (lane == 0) {\n        product[row] = value - beta * previous[row];\n        if (step == 0) {\n          row_energy[row] = energy;\n          row_off[row] = energy - diagonal_energy;\n        }\n      }\n    }\n    __syncthreads();\n\n    // The old route launched a second kernel that sampled 64 rows for this\n    // gate.  The first Lanczos matvec already reads every matrix element, so\n    // accumulate the same row-energy criterion from those resident values.\n    if (step == 0) {\n      float local_maximum = 0.0f;\n      float local_minimum = 3.4e38f;\n      float local_off = 0.0f;\n      for (int row = tid; row < N; row += blockDim.x) {\n        local_maximum = fmaxf(local_maximum, row_energy[row]);\n        local_minimum = fminf(local_minimum, row_energy[row]);\n        local_off = fmaxf(local_off, row_off[row]);\n      }\n      #pragma unroll\n      for (int delta = 16; delta > 0; delta >>= 1) {\n        local_maximum = fmaxf(local_maximum,\n            __shfl_down_sync(0xffffffffu, local_maximum, delta));\n        local_minimum = fminf(local_minimum,\n            __shfl_down_sync(0xffffffffu, local_minimum, delta));\n        local_off = fmaxf(local_off,\n            __shfl_down_sync(0xffffffffu, local_off, delta));\n      }\n      if (lane == 0) {\n        warp_maximum[warp] = local_maximum;\n        warp_minimum[warp] = local_minimum;\n        warp_off[warp] = local_off;\n      }\n      __syncthreads();\n      if (warp == 0) {\n        local_maximum = lane < WARPS ? warp_maximum[lane] : 0.0f;\n        local_minimum = lane < WARPS ? warp_minimum[lane] : 3.4e38f;\n        local_off = lane < WARPS ? warp_off[lane] : 0.0f;\n        #pragma unroll\n        for (int delta = 16; delta > 0; delta >>= 1) {\n          local_maximum = fmaxf(local_maximum,\n              __shfl_down_sync(0xffffffffu, local_maximum, delta));\n          local_minimum = fminf(local_minimum,\n              __shfl_down_sync(0xffffffffu, local_minimum, delta));\n          local_off = fmaxf(local_off,\n              __shfl_down_sync(0xffffffffu, local_off, delta));\n        }\n        if (lane == 0) {\n          const float dynamic = local_maximum\n              / fmaxf(local_minimum, 1.0e-30f);\n          dense_flags[batch] = dynamic > 32.0f && dynamic < 256.0f\n              && local_off > 1.0e-20f * local_maximum;\n        }\n      }\n      __syncthreads();\n    }\n\n    float partial = 0.0f;\n    for (int row = tid; row < N; row += blockDim.x)\n      partial = fmaf(current[row], product[row], partial);\n    partial = e096_warp_sum(partial);\n    if (lane == 0) warp_partial[warp] = partial;\n    __syncthreads();\n    if (warp == 0) {\n      float value = lane < WARPS ? warp_partial[lane] : 0.0f;\n      value = e096_warp_sum(value);\n      if (lane == 0) scalar = value;\n    }\n    __syncthreads();\n    const float alpha = scalar;\n    if (tid == 0) diagonal[step] = alpha;\n\n    partial = 0.0f;\n    for (int row = tid; row < N; row += blockDim.x) {\n      const float value = product[row] - alpha * current[row];\n      product[row] = value;\n      partial = fmaf(value, value, partial);\n    }\n    partial = e096_warp_sum(partial);\n    if (lane == 0) warp_partial[warp] = partial;\n    __syncthreads();\n    if (warp == 0) {\n      float value = lane < WARPS ? warp_partial[lane] : 0.0f;\n      value = e096_warp_sum(value);\n      if (lane == 0) scalar = sqrtf(fmaxf(value, 1.0e-40f));\n    }\n    __syncthreads();\n    const float next_beta = scalar;\n    if (step < 2 && tid == 0) off[step] = next_beta;\n    for (int row = tid; row < N; row += blockDim.x) {\n      previous[row] = current[row];\n      current[row] = product[row] / next_beta;\n    }\n    beta = next_beta;\n    __syncthreads();\n  }\n\n  if (tid == 0) {\n    const float a = diagonal[0];\n    const float d = diagonal[1];\n    const float f = diagonal[2];\n    const float b = off[0];\n    const float e = off[1];\n    const float q = (a + d + f) * (1.0f / 3.0f);\n    const float aa = a - q;\n    const float dd = d - q;\n    const float ff = f - q;\n    const float p = sqrtf(fmaxf(\n        (aa * aa + dd * dd + ff * ff + 2.0f * (b * b + e * e))\n            * (1.0f / 6.0f), 1.0e-30f));\n    const float ia = aa / p;\n    const float id = dd / p;\n    const float iff = ff / p;\n    const float ib = b / p;\n    const float ie = e / p;\n    const float determinant = ia * (id * iff - ie * ie) - ib * ib * iff;\n    const float r = fminf(1.0f, fmaxf(-1.0f, 0.5f * determinant));\n    const float phi = acosf(r) * (1.0f / 3.0f);\n    const float maximum = q + 2.0f * p * cosf(phi);\n    const float minimum = q + 2.0f * p * cosf(phi + 2.0943951023931953f);\n    lower[batch] = minimum;\n    upper[batch] = maximum;\n    median[batch] = 3.0f * q - minimum - maximum;\n  }\n}\n'


def _e2993_n352_probe_scale_source():
    source = _E096_LANCZOS3_SOURCE
    replacements = (
        (
            '    bool* __restrict__ dense_flags) {',
            '    bool* __restrict__ dense_flags,\n'
            '    float* __restrict__ matrix_scale) {',
        ),
        (
            '  __shared__ float row_off[N];',
            '  __shared__ float row_off[N];\n'
            '  __shared__ float row_l1[N];',
        ),
        (
            '  __shared__ float warp_off[WARPS];',
            '  __shared__ float warp_off[WARPS];\n'
            '  __shared__ float warp_l1[WARPS];',
        ),
        (
            '      float diagonal_energy = 0.0f;',
            '      float diagonal_energy = 0.0f;\n'
            '      float l1 = 0.0f;',
        ),
        (
            '          energy = fmaf(a, a, energy);',
            '          energy = fmaf(a, a, energy);\n'
            '          l1 += fabsf(a);',
        ),
        (
            '        diagonal_energy = e096_warp_sum(diagonal_energy);',
            '        diagonal_energy = e096_warp_sum(diagonal_energy);\n'
            '        l1 = e096_warp_sum(l1);',
        ),
        (
            '          row_off[row] = energy - diagonal_energy;',
            '          row_off[row] = energy - diagonal_energy;\n'
            '          row_l1[row] = l1;',
        ),
        (
            '      float local_off = 0.0f;\n'
            '      for (int row = tid; row < N; row += blockDim.x) {',
            '      float local_off = 0.0f;\n'
            '      float local_l1 = 0.0f;\n'
            '      for (int row = tid; row < N; row += blockDim.x) {',
        ),
        (
            '        local_off = fmaxf(local_off, row_off[row]);',
            '        local_off = fmaxf(local_off, row_off[row]);\n'
            '        local_l1 = fmaxf(local_l1, row_l1[row]);',
        ),
        (
            '        local_off = fmaxf(local_off,\n'
            '            __shfl_down_sync(0xffffffffu, local_off, delta));',
            '        local_off = fmaxf(local_off,\n'
            '            __shfl_down_sync(0xffffffffu, local_off, delta));\n'
            '        local_l1 = fmaxf(local_l1,\n'
            '            __shfl_down_sync(0xffffffffu, local_l1, delta));',
        ),
        (
            '        warp_off[warp] = local_off;',
            '        warp_off[warp] = local_off;\n'
            '        warp_l1[warp] = local_l1;',
        ),
        (
            '        local_off = lane < WARPS ? warp_off[lane] : 0.0f;',
            '        local_off = lane < WARPS ? warp_off[lane] : 0.0f;\n'
            '        local_l1 = lane < WARPS ? warp_l1[lane] : 0.0f;',
        ),
        (
            '          local_off = fmaxf(local_off,\n'
            '              __shfl_down_sync(0xffffffffu, local_off, delta));',
            '          local_off = fmaxf(local_off,\n'
            '              __shfl_down_sync(0xffffffffu, local_off, delta));\n'
            '          local_l1 = fmaxf(local_l1,\n'
            '              __shfl_down_sync(0xffffffffu, local_l1, delta));',
        ),
        (
            '              && local_off > 1.0e-20f * local_maximum;',
            '              && local_off > 1.0e-20f * local_maximum;\n'
            '          matrix_scale[batch] = local_l1;',
        ),
    )
    for old, new in replacements:
        if source.count(old) != 1:
            raise RuntimeError('n352 probe-scale template changed')
        source = source.replace(old, new, 1)
    return source


@memo(maxsize=1)
def _e096_lanczos3_kernel():
    return CUDAKernel(
        _fast_nvrtc_compile(_e2993_n352_probe_scale_source(), _E096_LANCZOS3_NAME),
        _E096_LANCZOS3_NAME,
    )


@torch.no_grad()
def _e096_fused_lanczos3(
    matrix: torch.Tensor,
    *,
    steps: int = 3,
    probes: int = 1,
    dense_flags: torch.Tensor | None = None,
    return_scale: bool = False,
):
    if matrix.shape[-1] != 352 or steps != 3 or probes != 1:
        return stochastic_lanczos_stats(matrix, steps=steps, probes=probes)
    median = torch.empty((matrix.shape[0],), device=matrix.device)
    lower = torch.empty_like(median)
    upper = torch.empty_like(median)
    matrix_scale = torch.empty_like(median)
    if dense_flags is None:
        dense_flags = torch.empty((matrix.shape[0],), device=matrix.device, dtype=torch.bool)
    _e096_lanczos3_kernel().launch(
        (matrix.shape[0], 1, 1),
        (512, 1, 1),
        (matrix, median, lower, upper, dense_flags, matrix_scale),
    )
    stats = median, lower, upper
    return (stats, matrix_scale) if return_scale else stats


@torch.no_grad()
def _e133_n352_probe(matrix: torch.Tensor):
    dense_flags = torch.empty((matrix.shape[0],), device=matrix.device, dtype=torch.bool)
    stats, matrix_scale = _e096_fused_lanczos3(
        matrix, dense_flags=dense_flags, return_scale=True
    )
    return stats, dense_flags, matrix_scale


@triton.jit
def _e202_n352_symmetric_square_kernel(matrix, output, n: tl.constexpr, block: tl.constexpr):
    batch = tl.program_id(0)
    tile = tl.program_id(1)
    tile_m = tl.where(
        tile < 6,
        0,
        tl.where(
            tile < 11, 1, tl.where(tile < 15, 2, tl.where(tile < 18, 3, tl.where(tile < 20, 4, 5)))
        ),
    )
    base = tl.where(
        tile_m == 0,
        0,
        tl.where(
            tile_m == 1,
            6,
            tl.where(tile_m == 2, 11, tl.where(tile_m == 3, 15, tl.where(tile_m == 4, 18, 20))),
        ),
    )
    tile_n = tile_m + tile - base
    rows = tile_m * block + tl.arange(0, block)
    cols = tile_n * block + tl.arange(0, block)
    accumulator = tl.zeros((block, block), tl.float32)
    for start in tl.range(0, n, block, num_stages=3):
        inner = start + tl.arange(0, block)
        left = tl.load(
            matrix + batch * n * n + rows[:, None] * n + inner[None, :],
            mask=(rows[:, None] < n) & (inner[None, :] < n),
            other=0.0,
        )
        right = tl.load(
            matrix + batch * n * n + inner[:, None] * n + cols[None, :],
            mask=(inner[:, None] < n) & (cols[None, :] < n),
            other=0.0,
        )
        accumulator += tl.dot(left, right)
    if tile_n == tile_m:
        accumulator = 0.5 * (accumulator + tl.trans(accumulator))
    mask = (rows[:, None] < n) & (cols[None, :] < n)
    tl.store(output + batch * n * n + rows[:, None] * n + cols[None, :], accumulator, mask=mask)
    tl.store(
        output + batch * n * n + cols[:, None] * n + rows[None, :],
        tl.trans(accumulator),
        mask=tl.trans(mask),
    )


@triton.jit
def _e202_n352_symmetric_sign_update_kernel(
    matrix, square, output, n: tl.constexpr, block: tl.constexpr, alpha: tl.constexpr
):
    batch = tl.program_id(0)
    tile = tl.program_id(1)
    tile_m = tl.where(
        tile < 6,
        0,
        tl.where(
            tile < 11, 1, tl.where(tile < 15, 2, tl.where(tile < 18, 3, tl.where(tile < 20, 4, 5)))
        ),
    )
    base = tl.where(
        tile_m == 0,
        0,
        tl.where(
            tile_m == 1,
            6,
            tl.where(tile_m == 2, 11, tl.where(tile_m == 3, 15, tl.where(tile_m == 4, 18, 20))),
        ),
    )
    tile_n = tile_m + tile - base
    rows = tile_m * block + tl.arange(0, block)
    cols = tile_n * block + tl.arange(0, block)
    accumulator = tl.zeros((block, block), tl.float32)
    for start in tl.range(0, n, block, num_stages=3):
        inner = start + tl.arange(0, block)
        left = tl.load(
            matrix + batch * n * n + rows[:, None] * n + inner[None, :],
            mask=(rows[:, None] < n) & (inner[None, :] < n),
            other=0.0,
        )
        right = tl.load(
            square + batch * n * n + inner[:, None] * n + cols[None, :],
            mask=(inner[:, None] < n) & (cols[None, :] < n),
            other=0.0,
        )
        accumulator += tl.dot(left, right)
    old = tl.load(
        matrix + batch * n * n + rows[:, None] * n + cols[None, :],
        mask=(rows[:, None] < n) & (cols[None, :] < n),
        other=0.0,
    ).to(tl.float32)
    result = alpha * old + (1.0 - alpha) * accumulator
    if tile_n == tile_m:
        result = 0.5 * (result + tl.trans(result))
    mask = (rows[:, None] < n) & (cols[None, :] < n)
    tl.store(output + batch * n * n + rows[:, None] * n + cols[None, :], result, mask=mask)
    tl.store(
        output + batch * n * n + cols[:, None] * n + rows[None, :],
        tl.trans(result),
        mask=tl.trans(mask),
    )


@torch.no_grad()
def _e202_n352_symmetric_sign(
    sign: torch.Tensor, steps: int, *, growth_alpha: float = 1.5, growth_steps: int = 0
):
    grid = sign.shape[0], 21, 1
    square = torch.empty_like(sign)
    buffer = torch.empty_like(sign)
    if steps == 7 and growth_alpha == 1.5 and growth_steps == 0:
        schedule = (1.25, 2.10, 2.10, 2.10, 1.50, 1.50)
    else:
        schedule = tuple(
            growth_alpha if iteration < growth_steps else 1.5 for iteration in range(steps)
        )
    for alpha in schedule:
        _e202_n352_symmetric_square_kernel[grid](
            sign, square, n=352, block=64, num_warps=4, num_stages=1
        )
        _e202_n352_symmetric_sign_update_kernel[grid](
            sign,
            square,
            buffer,
            n=352,
            block=64,
            alpha=alpha,
            num_warps=4,
            num_stages=1,
        )
        sign, buffer = buffer, sign
    return sign


@torch.no_grad()
def _e202_n352_symmetric_square(matrix: torch.Tensor):
    output = torch.empty_like(matrix)
    _e202_n352_symmetric_square_kernel[matrix.shape[0], 21, 1](
        matrix, output, n=352, block=64, num_warps=4, num_stages=1
    )
    return output


_E202_N352_POTRF176_NAME = 'e202_n352_potrf176_wmma_tf32x3'


def _e202_wmma_potrf_source(n: int, name: str):
    source = _N176_CHOLESKYQR_SOURCE.replace(
        '#include <cuda_runtime.h>',
        '#include <cuda_runtime.h>\n#include <mma.h>\nnamespace wmma=nvcuda::wmma;',
        1,
    ).replace('potrf176_block16_ridge', name, 1)
    if n != 176:
        source = source.replace('constexpr int N = 176;', f'constexpr int N = {n};', 1)
    old = '        for (int index = tid; index < NN; index += (int)blockDim.x) {\n            const int row = index / N;\n            const int column = index - row * N;\n            if (row >= end && column >= end && row >= column) {\n                float value = factor[index];\n                #pragma unroll\n                for (int k_offset = 0; k_offset < PANEL; ++k_offset) {\n                    const int k = panel + k_offset;\n                    if (k >= N) break;\n                    value = fmaf(-factor[row * N + k],\n                                 factor[column * N + k], value);\n                }\n                factor[index] = value;\n            }\n        }\n        __syncthreads();'
    new = '        const int warp = tid >> 5;\n        const int trailing_tiles = (N - end) / 16;\n        for (int tile = warp; tile < trailing_tiles * trailing_tiles;\n             tile += blockDim.x / 32) {\n            const int tile_row = tile / trailing_tiles;\n            const int tile_col = tile - tile_row * trailing_tiles;\n            if (tile_row >= tile_col) {\n                const int row = end + 16 * tile_row;\n                const int col = end + 16 * tile_col;\n                wmma::fragment<wmma::accumulator,16,16,8,float> acc;\n                wmma::load_matrix_sync(acc, factor + row * N + col,\n                                       N, wmma::mem_row_major);\n                #pragma unroll\n                for (int k0 = 0; k0 < 16; k0 += 8) {\n                    wmma::fragment<wmma::matrix_a,16,16,8,\n                        wmma::precision::tf32,wmma::row_major> a;\n                    wmma::fragment<wmma::matrix_a,16,16,8,\n                        wmma::precision::tf32,wmma::row_major> al;\n                    wmma::fragment<wmma::matrix_b,16,16,8,\n                        wmma::precision::tf32,wmma::col_major> b;\n                    wmma::fragment<wmma::matrix_b,16,16,8,\n                        wmma::precision::tf32,wmma::col_major> bl;\n                    wmma::load_matrix_sync(a, factor + row * N + panel + k0, N);\n                    wmma::load_matrix_sync(b, factor + col * N + panel + k0, N);\n                    #pragma unroll\n                    for (int item = 0; item < a.num_elements; ++item) {\n                        const float value = a.x[item];\n                        const float high = wmma::__float_to_tf32(value);\n                        a.x[item] = -high;\n                        al.x[item] = -wmma::__float_to_tf32(value - high);\n                    }\n                    #pragma unroll\n                    for (int item = 0; item < b.num_elements; ++item) {\n                        const float value = b.x[item];\n                        const float high = wmma::__float_to_tf32(value);\n                        b.x[item] = high;\n                        bl.x[item] = wmma::__float_to_tf32(value - high);\n                    }\n                    wmma::mma_sync(acc, a, b, acc);\n                    wmma::mma_sync(acc, al, b, acc);\n                    wmma::mma_sync(acc, a, bl, acc);\n                }\n                wmma::store_matrix_sync(\n                    factor + row * N + col, acc, N, wmma::mem_row_major);\n            }\n        }\n        __syncthreads();'
    if source.count(old) != 1:
        raise RuntimeError('WMMA POTRF trailing template changed')
    return source.replace(old, new, 1)


@memo(maxsize=1)
def _e202_n352_potrf176_kernel():
    source = _e202_wmma_potrf_source(176, _E202_N352_POTRF176_NAME)
    return CUDAKernel(
        _fast_nvrtc_compile(source, _E202_N352_POTRF176_NAME), _E202_N352_POTRF176_NAME
    )


@torch.no_grad()
def _e202_n352_cqr176(
    matrix: torch.Tensor, precision: str = 'highest', trsm_fn=None
):
    batch, rows, _ = matrix.shape
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(precision)
    gram = matrix.mT @ matrix
    torch.set_float32_matmul_precision(previous)
    lower = gram
    _e202_n352_potrf176_kernel().launch(
        (batch, 1, 1), (640, 1, 1), (gram, lower, batch, 1e-06), shared_mem=(176 * 176 + 1) * 4
    )
    if trsm_fn is not None:
        return trsm_fn(matrix, lower)
    _n176_choleskyqr_kernel('right_trsm176_block16_rows16').launch(
        (batch, (rows + 15) // 16, 1),
        (256, 1, 1),
        (matrix, lower, matrix, batch, rows),
        shared_mem=176 * 16 * 4,
    )
    return matrix


@torch.no_grad()
def _e202_n352_child176_eigh(data: torch.Tensor):
    batch = data.shape[0]
    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device)
    saved = torch.empty_like(data)
    diagonal = torch.empty_like(values)
    off_diagonal = torch.empty_like(values)
    timers = torch.empty((batch, 5), device=data.device, dtype=torch.int64)
    panel_total = (176 - 2 + 31) // 32
    triangular = torch.empty((batch, panel_total, 32, 32), device=data.device, dtype=torch.float32)
    _e185_reduce176_block4_kernel().launch(
        (batch, 1, 1),
        (768, 1, 1),
        (data, saved, diagonal, off_diagonal, timers),
        shared_mem=_E185_N176_BLOCK4_SHARED_BYTES,
    )
    _e1762_solve176_pdl_kernel(20).launch(
        (batch * 2, 1, 1),
        (256, 1, 1),
        (saved, diagonal, off_diagonal, vectors, values, timers),
        shared_mem=_E148_SOLVE176_SHARED_BYTES,
    )
    _householder_compact_t16_kernel[batch, panel_total](
        saved,
        triangular,
        176,
        panel_total,
        panel_width=32,
        block_rows=16,
        num_warps=2,
        num_stages=2,
        launch_pdl=True,
    )
    return _e1762_tensor_wy_apply_saved_(vectors, saved, triangular), values


@torch.no_grad()
def _e202_n352_low_only_split(
    data: torch.Tensor, lanczos_stats: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
):
    batch, n, _ = data.shape
    rank = n // 2
    eye = torch.eye(n, device=data.device).expand(batch, -1, -1)
    center = data.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    _, lower, upper = lanczos_stats
    radius = torch.maximum((lower - center).abs(), (upper - center).abs()).clamp_min(1e-20) * 1.2
    sign = _shift_scale_symmetric_half(data, center, radius)
    sign = _e202_n352_symmetric_sign(sign, 7)
    low_projector = _e483_half_sign_projector(sign)
    operator = _e202_n352_symmetric_square(low_projector)
    operator = _e202_n352_symmetric_square(operator)
    low = operator[:, :, :rank].contiguous()
    low = _e202_n352_cqr176(low)
    low = operator @ low
    low = _e202_n352_cqr176(low)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('highest')
    high = eye[:, :, rank:] - low @ low[:, rank:, :].mT
    high = torch.baddbmm(high, low, low.mT @ high, beta=1.0, alpha=-1.0)
    torch.set_float32_matmul_precision('high')
    high = _e202_n352_cqr176(high)
    basis = torch.cat((low, high), dim=-1)
    transformed = basis.mT @ data @ basis
    torch.set_float32_matmul_precision(previous)
    children = torch.cat(
        (transformed[:, :rank, :rank], transformed[:, rank:, rank:]), dim=0
    ).contiguous()
    return basis, children


@torch.no_grad()
def _e202_small_n352_eigh(
    data: torch.Tensor,
    *,
    lanczos_stats: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
):
    batch, n, _ = data.shape
    rank = n // 2
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('high')
    try:
        if lanczos_stats is None:
            lanczos_stats = _e096_fused_lanczos3(data, steps=3, probes=1)
        basis, children = _e202_n352_low_only_split(data, lanczos_stats)
        child_vectors, child_values = _e202_n352_child176_eigh(children)
        vectors = torch.empty_like(data)
        torch.bmm(basis[:, :, :rank], child_vectors[:batch], out=vectors[:, :, :rank])
        torch.bmm(basis[:, :, rank:], child_vectors[batch:], out=vectors[:, :, rank:])
        values = torch.cat((child_values[:batch], child_values[batch:]), dim=-1)
        begin, end = rank - 12, rank + 12
        window = vectors[:, :, begin:end]
        rotation, local_values = _small_n24_eigh(window.mT @ data @ window)
        vectors[:, :, begin:end] = window @ rotation
        values[:, begin:end] = local_values
        values, order = values.sort(dim=-1)
        vectors = vectors.gather(2, order[:, None, :].expand(-1, n, -1))
        torch.set_float32_matmul_precision('highest')
        gram = vectors.mT @ vectors
        vectors = torch.baddbmm(vectors, vectors, gram, beta=1.5, alpha=-0.5)
        return vectors, values
    finally:
        torch.set_float32_matmul_precision(previous)


_E2676_N352_CERTIFICATE_RESIDUAL_NAME = 'e2676_n352_residual_m176n16'
_E2676_N352_CERTIFICATE_FINISH_NAME = 'e2676_n352_finish16'


@memo(maxsize=1)
def _e2676_n352_certificate_kernels():
    residual_source = (
        _e2167_dense_certificate_residual_source()
        .replace(
            _E2167_DENSE_CERTIFICATE_RESIDUAL_NAME,
            _E2676_N352_CERTIFICATE_RESIDUAL_NAME,
        )
        .replace(
            'constexpr int N=512,BM=256,BN=16,BK=64;',
            'constexpr int N=352,BM=176,BN=16,BK=64;',
        )
        .replace(
            'at[x]=__float2half_rn(a[base+(long long)(row0+r)*N+start+k]*inv_scale);',
            'at[x]=start+k<N?__float2half_rn(a[base+(long long)(row0+r)*N+start+k]*inv_scale):__float2half_rn(0.f);',
        )
        .replace(
            'bt[x]=p<count?__float2half_rn(q[base+(long long)(start+k)*N+c]):__float2half_rn(0.f);',
            'bt[x]=p<count&&start+k<N?__float2half_rn(q[base+(long long)(start+k)*N+c]):__float2half_rn(0.f);',
        )
    )
    finish_source = _E2167_DENSE_CERTIFICATE_FINISH_SOURCE.replace(
        _E2167_DENSE_CERTIFICATE_FINISH_NAME,
        _E2676_N352_CERTIFICATE_FINISH_NAME,
    ).replace('constexpr int N=512;', 'constexpr int N=352;')
    return (
        CUDAKernel(
            _fast_nvrtc_compile(
                residual_source, _E2676_N352_CERTIFICATE_RESIDUAL_NAME
            ),
            _E2676_N352_CERTIFICATE_RESIDUAL_NAME,
        ),
        CUDAKernel(
            _fast_nvrtc_compile(finish_source, _E2676_N352_CERTIFICATE_FINISH_NAME),
            _E2676_N352_CERTIFICATE_FINISH_NAME,
        ),
    )


@memo(maxsize=4)
def _e2676_n352_certificate_indices(device: int):
    return torch.cat(
        (
            torch.arange(160, 168, device=device),
            torch.arange(344, 352, device=device),
        )
    ).to(torch.int32)


_E2992_N352_NORM_GUARD_NAME = 'e2992_n352_inplace_norm_guard'
_E2992_N352_NORM_GUARD_SOURCE = r'''
#include <cuda_runtime.h>
__device__ __forceinline__ float e2992_max(float value) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    value = fmaxf(
        value, __shfl_down_sync(0xffffffffu, value, offset));
  return value;
}
extern "C" __global__ __launch_bounds__(352, 1)
void e2992_n352_inplace_norm_guard(
    const float* __restrict__ vectors,
    const float* __restrict__ values,
    const float* __restrict__ scale,
    const float* __restrict__ sums,
    const bool* __restrict__ deferred,
    bool* __restrict__ risk,
    const bool* __restrict__ route_flags,
    int batch,
    int enforce_route,
    int fuse_finish,
    float threshold) {
  constexpr int N = 352;
  constexpr int WARPS = 11;
  const int matrix = blockIdx.x;
  const int column = threadIdx.x;
  const int lane = column & 31;
  const int warp = column >> 5;
  if (matrix >= batch) return;
  const long long base = (long long)matrix * N * N;
  __shared__ float eigen_warp[4];
  __shared__ float norm_warp[4];
  __shared__ float adjacent_warp[4];
  __shared__ float ordering_warp[4];
  __shared__ float scale_warp[4];
  if (fuse_finish) {
    constexpr int COUNT = 16;
    const float inf = __int_as_float(0x7f800000);
    float eigen = column < COUNT
        ? sums[(long long)matrix * 256 + column] : 0.0f;
    float selected_norm = column < COUNT
        ? fabsf(sums[(long long)matrix * 256 + COUNT + column] - 1.0f)
        : 0.0f;
    float adjacent = column < COUNT
        ? fabsf(sums[(long long)matrix * 256 + 2 * COUNT + column])
        : 0.0f;
    eigen = isfinite(eigen) ? eigen : inf;
    selected_norm = isfinite(selected_norm) ? selected_norm : inf;
    adjacent = isfinite(adjacent) ? adjacent : inf;
    eigen = e2992_max(eigen);
    selected_norm = e2992_max(selected_norm);
    adjacent = e2992_max(adjacent);
    float ordering = -1.0e30f;
    float value_scale = 1.0f;
    if (column < 128) {
      for (int item = column; item < N; item += 128) {
        const float value = values[(long long)matrix * N + item];
        if (!isfinite(value)) {
          ordering = inf;
          value_scale = inf;
        } else {
          value_scale = fmaxf(value_scale, fabsf(value));
          if (item + 1 < N) {
            const float next = values[(long long)matrix * N + item + 1];
            ordering = !isfinite(next)
                ? inf : fmaxf(ordering, value - next);
          }
        }
      }
    }
    ordering = e2992_max(ordering);
    value_scale = e2992_max(value_scale);
    if (lane == 0 && warp < 4) {
      eigen_warp[warp] = eigen;
      norm_warp[warp] = selected_norm;
      adjacent_warp[warp] = adjacent;
      ordering_warp[warp] = ordering;
      scale_warp[warp] = value_scale;
    }
    __syncthreads();
    if (warp == 0) {
      eigen = e2992_max(lane < 4 ? eigen_warp[lane] : 0.0f);
      selected_norm = e2992_max(lane < 4 ? norm_warp[lane] : 0.0f);
      adjacent = e2992_max(lane < 4 ? adjacent_warp[lane] : 0.0f);
      ordering = e2992_max(lane < 4 ? ordering_warp[lane] : -1.0e30f);
      value_scale = e2992_max(lane < 4 ? scale_warp[lane] : 1.0f);
      if (lane == 0) {
        const float eigen_score = eigen / fmaxf(scale[matrix], 1.0e-30f);
        const float ordering_score = ordering / value_scale;
        risk[matrix] = !isfinite(eigen_score) || !isfinite(ordering_score)
            || !isfinite(selected_norm) || !isfinite(adjacent)
            || eigen_score > 0.95f * 200.0f * N * 1.1920928955078125e-7f
            || selected_norm > 0.002f || adjacent > 0.002f
            || ordering_score > 0.975f * 100.0f * N
                * 1.1920928955078125e-7f;
      }
    }
    __syncthreads();
  }
  float norm = 0.0f;
  #pragma unroll 4
  for (int row = 0; row < N; ++row) {
    const float value = vectors[base + (long long)row * N + column];
    norm = fmaf(value, value, norm);
  }
  int bad = !isfinite(norm) || fabsf(norm - 1.0f) > threshold;
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    bad |= __shfl_down_sync(0xffffffffu, bad, offset);
  __shared__ int warp_bad[WARPS];
  if (lane == 0) warp_bad[warp] = bad;
  __syncthreads();
  if (column == 0) {
    int any = 0;
    #pragma unroll
    for (int item = 0; item < WARPS; ++item) any |= warp_bad[item];
    int route_bad = 0;
    if (enforce_route) {
      for (int item = 0; item < batch; ++item)
        route_bad |= !route_flags[item];
    }
    if (any || route_bad) risk[matrix] = true;
  }
}
'''


@memo(maxsize=1)
def _e2992_n352_norm_guard_kernel():
    return CUDAKernel(
        _fast_nvrtc_compile(
            _E2992_N352_NORM_GUARD_SOURCE, _E2992_N352_NORM_GUARD_NAME
        ),
        _E2992_N352_NORM_GUARD_NAME,
    )


@torch.no_grad()
def _e202_guarded_small_n352_eigh(
    data: torch.Tensor,
    *,
    lanczos_stats: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    matrix_scale: torch.Tensor | None = None,
    route_flags: torch.Tensor | None = None,
):
    vectors, values = _e202_small_n352_eigh(data, lanczos_stats=lanczos_stats)
    batch = data.shape[0]
    if matrix_scale is None:
        matrix_scale = data.abs().sum(dim=1).amax(dim=1)
    sums = torch.zeros((batch, 256), device=data.device)
    risk = torch.empty((batch,), device=data.device, dtype=torch.bool)
    deferred = (
        torch.zeros_like(risk)
        if _certificate_reason_ledger is not None
        else risk
    )
    device = data.device.index
    if device is None:
        device = torch.cuda.current_device()
    indices = _e2676_n352_certificate_indices(device)
    residual, finish = _e2676_n352_certificate_kernels()
    residual.launch(
        (batch, 2, 1),
        (352, 1, 1),
        (data, vectors, values, matrix_scale, indices, sums, batch, 16),
        shared_mem=47104,
    )
    if _certificate_reason_ledger is not None:
        finish.launch(
            (batch, 1, 1),
            (128, 1, 1),
            (values, matrix_scale, sums, deferred, risk, batch, 16, 0.95),
        )
    if _certificate_reason_ledger is None:
        # The finish kernel has initialized the bool risk buffer.  Fold the
        # all-column norm guard into it directly instead of materializing an
        # int32 buffer plus compare and OR kernels.
        _e2992_n352_norm_guard_kernel().launch(
            (batch, 1, 1),
            (352, 1, 1),
            (
                vectors,
                values,
                matrix_scale,
                sums,
                deferred,
                risk,
                risk if route_flags is None else route_flags,
                batch,
                int(route_flags is not None),
                1,
                0.002,
            ),
        )
        norm_risk = None
    else:
        # Diagnostic mode retains the per-reason norm mask used by the ledger.
        norm_risk = _e2073_column_norm_risk(vectors, 0.002)
        risk |= norm_risk
        route_risk = (
            torch.zeros_like(risk)
            if route_flags is None
            else ~route_flags.all().expand_as(risk)
        )
        risk |= route_risk
    if _certificate_reason_ledger is not None:
        eps = torch.finfo(torch.float32).eps
        eigen_score = sums[:, :16].amax(dim=1) / matrix_scale.clamp_min(1e-30)
        selected_norm = (sums[:, 16:32] - 1.0).abs().amax(dim=1)
        selected_adjacent = sums[:, 32:48].abs().amax(dim=1)
        value_scale = values.abs().amax(dim=1).clamp_min(1.0)
        ordering_score = (values[:, :-1] - values[:, 1:]).amax(dim=1) / value_scale
        finite_risk = ~(
            torch.isfinite(eigen_score)
            & torch.isfinite(selected_norm)
            & torch.isfinite(selected_adjacent)
            & torch.isfinite(ordering_score)
        )
        eigen_risk = eigen_score > 0.95 * 200.0 * 352.0 * eps
        selected_orthogonal_risk = (selected_norm > 0.002) | (selected_adjacent > 0.002)
        ordering_risk = ordering_score > 0.975 * 100.0 * 352.0 * eps
        classified = (
            finite_risk | eigen_risk | selected_orthogonal_risk | ordering_risk | norm_risk
        )
        unknown_risk = risk & ~(classified | route_risk)
        _certificate_reason_record(
            'n352_output',
            _certificate_reason_bits(
                risk,
                (_CERT_REASON_NONFINITE, finite_risk),
                (_CERT_REASON_EIGEN_RESIDUAL, eigen_risk),
                (_CERT_REASON_ORTHOGONALITY, selected_orthogonal_risk),
                (_CERT_REASON_ORDERING, ordering_risk),
                (_CERT_REASON_NORM, norm_risk),
                (_CERT_REASON_ROUTE, route_risk),
                (_CERT_REASON_ROUTE, unknown_risk),
            ),
            risk,
        )
    if bool(risk.any().item()):
        exact_values, exact_vectors = torch.linalg.eigh(data[risk].contiguous())
        vectors = vectors.clone()
        values = values.clone()
        vectors[risk] = exact_vectors
        values[risk] = exact_values
    return vectors, values


N = 256
BLOCK = 32










@memo(maxsize=64)
def _e549_upper_tile_pairs(device_index: int, tiles: int, first_column_tile: int = 0):
    rows = []
    columns = []
    for row in range(tiles):
        for column in range(max(row, first_column_tile), tiles):
            rows.append(row)
            columns.append(column)
    device = torch.device('cuda', device_index)
    return torch.tensor(rows, device=device, dtype=torch.int32), torch.tensor(
        columns, device=device, dtype=torch.int32
    )


@triton.jit
def _e549_symmetric_update_upper_kernel(
    matrix,
    panel,
    companion,
    output,
    pair_rows,
    pair_columns,
    n: tl.constexpr,
    active_start,
    panel_rows,
    block: tl.constexpr,
    use_tf32x3: tl.constexpr,
):
    batch = tl.program_id(0)
    pair = tl.program_id(1)
    tile_m = tl.load(pair_rows + pair)
    tile_n = tl.load(pair_columns + pair)
    rows = tile_m * block + tl.arange(0, block)
    cols = tile_n * block + tl.arange(0, block)
    rank = tl.arange(0, 32)
    row_mask = rows < n
    col_mask = cols < n
    old = tl.load(
        matrix + batch * n * n + rows[:, None] * n + cols[None, :],
        mask=row_mask[:, None] & col_mask[None, :],
        other=0.0,
    )
    local_rows = rows - active_start
    local_cols = cols - active_start
    vr = tl.load(
        panel + batch * panel_rows * 32 + local_rows[:, None] + rank[None, :] * panel_rows,
        mask=(local_rows[:, None] >= 0) & (local_rows[:, None] < panel_rows),
        other=0.0,
    )
    vc = tl.load(
        panel + batch * panel_rows * 32 + local_cols[:, None] + rank[None, :] * panel_rows,
        mask=(local_cols[:, None] >= 0) & (local_cols[:, None] < panel_rows),
        other=0.0,
    )
    wr = tl.load(
        companion + batch * n * 32 + rows[:, None] * 32 + rank[None, :],
        mask=row_mask[:, None],
        other=0.0,
    )
    wc = tl.load(
        companion + batch * n * 32 + cols[:, None] * 32 + rank[None, :],
        mask=col_mask[:, None],
        other=0.0,
    )
    if use_tf32x3:
        update = tl.dot(vr, tl.trans(wc), input_precision='tf32x3')
        update += tl.dot(wr, tl.trans(vc), input_precision='tf32x3')
    else:
        update = tl.dot(vr, tl.trans(wc), input_precision='tf32')
        update += tl.dot(wr, tl.trans(vc), input_precision='tf32')
    result = old - update
    tl.store(
        output + batch * n * n + rows[:, None] * n + cols[None, :],
        result,
        mask=row_mask[:, None] & col_mask[None, :],
    )
    tl.store(
        output + batch * n * n + cols[:, None] * n + rows[None, :],
        tl.trans(result),
        mask=(tile_m != tile_n) & col_mask[:, None] & row_mask[None, :],
    )


def _e549_symmetric_compact_block_update(
    matrix: torch.Tensor,
    panel: torch.Tensor,
    triangular: torch.Tensor,
    *,
    active_start: int,
    precision: str,
):
    batch = matrix.shape[0]
    n = matrix.shape[-1]
    panel_rows = n - active_start
    tiles = triton.cdiv(n, 64)
    product = torch.empty((batch, n, BLOCK), device=matrix.device)
    _compact_matrix_panel_kernel[batch, tiles](
        matrix,
        panel,
        product,
        n,
        active_start,
        panel_rows,
        block_m=64,
        block_k=64,
        use_tf32x3=precision == 'tf32x3',
        num_warps=8,
        num_stages=3,
    )
    companion = torch.empty_like(product)
    _compact_companion_kernel[batch, tiles](
        product,
        panel,
        triangular,
        companion,
        n,
        active_start,
        panel_rows,
        block_m=64,
        block_k=64,
        num_warps=8,
        num_stages=2,
    )
    device_index = matrix.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    pair_rows, pair_columns = _e549_upper_tile_pairs(device_index, tiles, active_start // 64)
    _e549_symmetric_update_upper_kernel[batch, pair_rows.numel()](
        matrix,
        panel,
        companion,
        matrix,
        pair_rows,
        pair_columns,
        n,
        active_start,
        panel_rows,
        block=64,
        use_tf32x3=precision == 'tf32x3',
        num_warps=8,
        num_stages=2,
    )
    return matrix






T32_NAME = 'blocked_build_t32'
T32_SOURCE = (
    _N352_GAU_T_SOURCE
    + '\nextern "C" __global__ __launch_bounds__(512, 1)\nvoid blocked_build_t32(const float* gram, const float* tau,\n                       float* output, long long tau_stride) {\n  constexpr int K = 32;\n  const int tid = threadIdx.x;\n  const int batch = blockIdx.x;\n  const float* gram_b = gram + batch * K * K;\n  const float* tau_b = tau + batch * tau_stride;\n  float* out_b = output + batch * K * K;\n  extern __shared__ float storage[];\n  float* lower = storage;\n  float* inverse = lower + K * K;\n  float* mid = inverse + K * K;\n\n  if (tid < K * K / 8) {\n    const int row = tid / (K / 8);\n    const int col = (tid - row * (K / 8)) * 8;\n    float values[8];\n    ldg_f32<8>(values, gram_b + row * K + col);\n    #pragma unroll\n    for (int item = 0; item < 8; ++item)\n      lower[row * K + col + item] = col + item < row ? values[item] : 0.0f;\n  }\n  __syncthreads();\n  build_t32_inverse_block<K>(lower, tau_b, inverse, mid);\n  __syncthreads();\n\n  if (tid < K * K / 8) {\n    const int row = tid / (K / 8);\n    const int col = (tid - row * (K / 8)) * 8;\n    float values[8];\n    #pragma unroll\n    for (int item = 0; item < 8; ++item)\n      values[item] = col + item <= row ? inverse[row * K + col + item] : 0.0f;\n    stg_f32<8>(out_b + row * K + col, values);\n  }\n}\n'
)


@memo(maxsize=1)
def _t32_kernel():
    return CUDAKernel(_fast_nvrtc_compile(T32_SOURCE, T32_NAME), T32_NAME)


_E197_FUSED_GRAM_T32_NAME = 'e197_fused_gram_t32'
_E197_FUSED_GRAM_T32_SOURCE = (
    _N352_GAU_T_SOURCE
    + '\nextern "C" __global__ __launch_bounds__(512, 1)\nvoid e197_fused_gram_t32(\n    const float* __restrict__ panel,\n    const float* __restrict__ tau,\n    float* __restrict__ output,\n    int panel_rows,\n    long long tau_stride) {\n  constexpr int K = 32;\n  const int tid = threadIdx.x;\n  const int batch = blockIdx.x;\n  const long long panel_base = (long long)batch * panel_rows * K;\n  const float* tau_b = tau + (long long)batch * tau_stride;\n  float* output_b = output + (long long)batch * K * K;\n  extern __shared__ float storage[];\n  float* lower = storage;\n  float* inverse = lower + K * K;\n  float* mid = inverse + K * K;\n\n  for (int index = tid; index < K * K; index += blockDim.x) {\n    const int row = index / K;\n    const int col = index - row * K;\n    float value = 0.0f;\n    if (col < row) {\n      for (int k = 0; k < panel_rows; ++k)\n        value = fmaf(\n            panel[panel_base + k + (long long)row * panel_rows],\n            panel[panel_base + k + (long long)col * panel_rows],\n            value);\n    }\n    lower[index] = value;\n  }\n  __syncthreads();\n  build_t32_inverse_block<K>(lower, tau_b, inverse, mid);\n  __syncthreads();\n  if (tid < K * K / 8) {\n    const int row = tid / (K / 8);\n    const int col = (tid - row * (K / 8)) * 8;\n    float values[8];\n    #pragma unroll\n    for (int item = 0; item < 8; ++item)\n      values[item] = col + item <= row\n          ? inverse[row * K + col + item] : 0.0f;\n    stg_f32<8>(output_b + row * K + col, values);\n  }\n}\n'
)


@memo(maxsize=1)
def _e197_fused_gram_t32_kernel():
    return CUDAKernel(
        _fast_nvrtc_compile(_E197_FUSED_GRAM_T32_SOURCE, _E197_FUSED_GRAM_T32_NAME),
        _E197_FUSED_GRAM_T32_NAME,
    )


_E834_ENTRY_SHARDED_GRAM_T32_NAME = 'e834_entry_sharded_gram_t32'
_E834_ENTRY_SHARDED_GRAM_T32_SOURCE = (
    _N352_GAU_T_SOURCE.replace(
        '#include <cuda_fp16.h>',
        '#include <cuda_fp16.h>\n#include <cooperative_groups.h>\nnamespace cg = cooperative_groups;',
        1,
    )
    + '\nextern "C" __global__ __cluster_dims__(4, 1, 1) __launch_bounds__(512, 1)\nvoid e834_entry_sharded_gram_t32(\n    const float* __restrict__ panel, const float* __restrict__ tau,\n    float* __restrict__ output, int panel_rows, long long tau_stride) {\n  constexpr int K = 32;\n  constexpr int CLUSTER = 4;\n  constexpr int ENTRIES = K * (K - 1) / 2;\n  constexpr int ENTRIES_PER_CTA = 128;\n  const int tid = threadIdx.x;\n  cg::cluster_group cluster = cg::this_cluster();\n  const int rank = cluster.block_rank();\n  const int batch = blockIdx.x / CLUSTER;\n  const long long panel_base = (long long)batch * panel_rows * K;\n  const float* tau_b = tau + (long long)batch * tau_stride;\n  float* output_b = output + (long long)batch * K * K;\n\n  extern __shared__ float storage[];\n  float* entries = storage;\n  float* lower = entries + ENTRIES;\n  float* inverse = lower + K * K;\n  float* mid = inverse + K * K;\n\n  const int ordinal = rank * ENTRIES_PER_CTA + tid;\n  if (tid < ENTRIES_PER_CTA && ordinal < ENTRIES) {\n    const int row = (1 + (int)sqrtf(1.0f + 8.0f * ordinal)) / 2;\n    const int col = ordinal - row * (row - 1) / 2;\n    float value = 0.0f;\n    for (int k = 0; k < panel_rows; ++k) {\n      value = fmaf(\n          panel[panel_base + k + (long long)row * panel_rows],\n          panel[panel_base + k + (long long)col * panel_rows], value);\n    }\n    entries[ordinal] = value;\n  }\n  cluster.sync();\n\n  if (rank == 0) {\n    for (int index = tid; index < K * K; index += blockDim.x)\n      lower[index] = 0.0f;\n    __syncthreads();\n    for (int item = tid; item < ENTRIES; item += blockDim.x) {\n      const int owner = item / ENTRIES_PER_CTA;\n      const float* remote = cluster.map_shared_rank(entries, owner);\n      const int row = (1 + (int)sqrtf(1.0f + 8.0f * item)) / 2;\n      const int col = item - row * (row - 1) / 2;\n      lower[row * K + col] = remote[item];\n    }\n    __syncthreads();\n    build_t32_inverse_block<K>(lower, tau_b, inverse, mid);\n    __syncthreads();\n    if (tid < K * K / 8) {\n      const int pack = tid;\n      const int row = pack / (K / 8);\n      const int col = (pack - row * (K / 8)) * 8;\n      float values[8];\n      #pragma unroll\n      for (int item = 0; item < 8; ++item) {\n        const int item_col = col + item;\n        values[item] = item_col <= row\n            ? inverse[row * K + item_col] : 0.0f;\n      }\n      stg_f32<8>(output_b + row * K + col, values);\n    }\n  }\n  cluster.sync();\n}\n'
)


def _e2020_direct_entry_gram_cluster_source():
    helper = '\ntemplate <typename T>\n__device__ __forceinline__ T* e2020_map_shared_rank(T* pointer, int rank) {\n  unsigned long long remote;\n  asm volatile("mapa.u64 %0, %1, %2;"\n               : "=l"(remote)\n               : "l"((unsigned long long)pointer), "r"(rank));\n  return reinterpret_cast<T*>(remote);\n}\n'
    source = _E834_ENTRY_SHARDED_GRAM_T32_SOURCE
    rewrites = (
        ('#include <cooperative_groups.h>\n', helper),
        ('namespace cg = cooperative_groups;\n', ''),
        ('  cg::cluster_group cluster = cg::this_cluster();\n', ''),
        ('  const int rank = cluster.block_rank();', '  const int rank = blockIdx.x & 3;'),
        ('cluster.map_shared_rank(entries, owner)', 'e2020_map_shared_rank(entries, owner)'),
        (
            '  cluster.sync();',
            '  asm volatile("barrier.cluster.arrive.aligned;" ::: "memory");\n  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");',
        ),
    )
    expected = 1, 1, 1, 1, 1, 2
    for (old, new), count in zip(rewrites, expected):
        if source.count(old) != count:
            raise RuntimeError('E2020 direct Gram cluster PTX anchor changed')
        source = source.replace(old, new)
    return source


@memo(maxsize=1)
def _e834_entry_sharded_gram_t32_kernel():
    source = _e2020_direct_entry_gram_cluster_source()
    return CUDAKernel(
        _fast_nvrtc_compile(source, _E834_ENTRY_SHARDED_GRAM_T32_NAME),
        _E834_ENTRY_SHARDED_GRAM_T32_NAME,
    )




_OWNED_N256_COLUMN_BASE_SOURCE = '\n#include <cuda_runtime.h>\n\nstatic __device__ __forceinline__ float warp_sum(float value) {\n    value += __shfl_down_sync(0xffffffffu, value, 16);\n    value += __shfl_down_sync(0xffffffffu, value, 8);\n    value += __shfl_down_sync(0xffffffffu, value, 4);\n    value += __shfl_down_sync(0xffffffffu, value, 2);\n    value += __shfl_down_sync(0xffffffffu, value, 1);\n    return value;\n}\n\nextern "C" __global__ void column_tiled_band_to_tridiagonal_512(\n    float* __restrict__ matrices,\n    float* __restrict__ reflectors\n) {\n    constexpr int n = 512;\n    constexpr int bandwidth = 63;\n    constexpr int storage_band = 64;\n    constexpr int max_blocks = 9;\n    const int tid = threadIdx.x;\n    const int lane = tid & 31;\n    const int warp = tid >> 5;\n    const int warps = blockDim.x / 32;\n    const int batch = blockIdx.x;\n    const long long matrix_base = (long long)batch * n * n;\n    const long long reflector_base =\n        (long long)batch * n * max_blocks * storage_band;\n\n    __shared__ float vectors[max_blocks][storage_band];\n    __shared__ float left_projection[storage_band];\n    __shared__ float right_projection[storage_band];\n    __shared__ float scalar;\n\n    for (int output_column = 0; output_column < n - 2; ++output_column) {\n        const int remaining = n - output_column - 2;\n        const int block_count = (remaining + bandwidth - 1) / bandwidth;\n        const int first_support = output_column + 1;\n\n        // Generate v_0 directly from the target band column.\n        if (warp == 0) {\n            const int length = min(bandwidth, n - first_support);\n            const int i0 = lane;\n            const int i1 = lane + 32;\n            float x0 = i0 < length ? matrices[\n                matrix_base + (long long)(first_support + i0) * n\n                + output_column] : 0.0f;\n            float x1 = i1 < length ? matrices[\n                matrix_base + (long long)(first_support + i1) * n\n                + output_column] : 0.0f;\n            float norm2 = warp_sum(x0 * x0 + x1 * x1);\n            float alpha = lane == 0\n                ? (x0 >= 0.0f ? -sqrtf(norm2) : sqrtf(norm2)) : 0.0f;\n            alpha = __shfl_sync(0xffffffffu, alpha, 0);\n            if (lane == 0) x0 -= alpha;\n            norm2 = warp_sum(x0 * x0 + x1 * x1);\n            float inverse_norm = lane == 0 && norm2 > 1.0e-40f\n                ? rsqrtf(norm2) : 0.0f;\n            inverse_norm = __shfl_sync(0xffffffffu, inverse_norm, 0);\n            x0 *= inverse_norm;\n            x1 *= inverse_norm;\n            vectors[0][i0] = x0;\n            vectors[0][i1] = x1;\n            const long long destination = reflector_base\n                + (long long)output_column * max_blocks * storage_band;\n            reflectors[destination + i0] = x0;\n            reflectors[destination + i1] = x1;\n        }\n        __syncthreads();\n\n        // The first column of H_k is all that is needed to create the next\n        // bulge: x_{k+1} = A[S_{k+1},S_k] H_k e_0.\n        for (int block = 1; block < block_count; ++block) {\n            const int previous_start = first_support + (block - 1) * bandwidth;\n            const int support_start = previous_start + bandwidth;\n            const int length = min(bandwidth, n - support_start);\n            for (int row = warp; row < length; row += warps) {\n                float dot = 0.0f;\n                for (int j = lane; j < bandwidth; j += 32) {\n                    const float h_column = (j == 0 ? 1.0f : 0.0f)\n                        - 2.0f * vectors[block - 1][j]\n                            * vectors[block - 1][0];\n                    dot += matrices[matrix_base\n                        + (long long)(support_start + row) * n\n                        + previous_start + j] * h_column;\n                }\n                dot = warp_sum(dot);\n                if (lane == 0) vectors[block][row] = dot;\n            }\n            __syncthreads();\n            if (warp == 0) {\n                const int i0 = lane;\n                const int i1 = lane + 32;\n                float x0 = i0 < length ? vectors[block][i0] : 0.0f;\n                float x1 = i1 < length ? vectors[block][i1] : 0.0f;\n                float norm2 = warp_sum(x0 * x0 + x1 * x1);\n                float alpha = lane == 0\n                    ? (x0 >= 0.0f ? -sqrtf(norm2) : sqrtf(norm2)) : 0.0f;\n                alpha = __shfl_sync(0xffffffffu, alpha, 0);\n                if (lane == 0) x0 -= alpha;\n                norm2 = warp_sum(x0 * x0 + x1 * x1);\n                float inverse_norm = lane == 0 && norm2 > 1.0e-40f\n                    ? rsqrtf(norm2) : 0.0f;\n                inverse_norm = __shfl_sync(0xffffffffu, inverse_norm, 0);\n                x0 *= inverse_norm;\n                x1 *= inverse_norm;\n                vectors[block][i0] = x0;\n                vectors[block][i1] = x1;\n                const long long destination = reflector_base\n                    + ((long long)output_column * max_blocks + block)\n                        * storage_band;\n                reflectors[destination + i0] = x0;\n                reflectors[destination + i1] = x1;\n            }\n            __syncthreads();\n        }\n\n        // Transform the one structurally nonzero prefix row against S_0.\n        if (warp == 0) {\n            const int prefix_row = output_column;\n            const int first_length = min(bandwidth, n - first_support);\n            float dot = 0.0f;\n            for (int j = lane; j < first_length; j += 32) {\n                dot += matrices[matrix_base + (long long)prefix_row * n\n                                + first_support + j] * vectors[0][j];\n            }\n            dot = warp_sum(dot);\n            dot = __shfl_sync(0xffffffffu, dot, 0);\n            for (int j = lane; j < first_length; j += 32) {\n                const float updated = matrices[\n                    matrix_base + (long long)prefix_row * n\n                    + first_support + j] - 2.0f * dot * vectors[0][j];\n                matrices[matrix_base + (long long)prefix_row * n\n                         + first_support + j] = updated;\n                matrices[matrix_base + (long long)(first_support + j) * n\n                         + prefix_row] = updated;\n            }\n        }\n        __syncthreads();\n\n        for (int block = 0; block < block_count; ++block) {\n            const int support_start = first_support + block * bandwidth;\n            const int length = min(bandwidth, n - support_start);\n\n            // Diagonal tile H_k A_kk H_k.\n            for (int row = warp; row < length; row += warps) {\n                float dot = 0.0f;\n                for (int j = lane; j < length; j += 32) {\n                    dot += matrices[matrix_base\n                        + (long long)(support_start + row) * n\n                        + support_start + j] * vectors[block][j];\n                }\n                dot = warp_sum(dot);\n                if (lane == 0) right_projection[row] = dot;\n            }\n            __syncthreads();\n            if (warp == 0) {\n                float projection = 0.0f;\n                if (lane < length) {\n                    projection += vectors[block][lane]\n                        * right_projection[lane];\n                }\n                if (lane + 32 < length) {\n                    projection += vectors[block][lane + 32]\n                        * right_projection[lane + 32];\n                }\n                projection = warp_sum(projection);\n                if (lane == 0) scalar = projection;\n            }\n            __syncthreads();\n            const float diagonal_scalar = scalar;\n            for (int row = warp; row < length; row += warps) {\n                const float u_row = vectors[block][row];\n                const float w_row = 2.0f\n                    * (right_projection[row] - u_row * diagonal_scalar);\n                for (int j = lane; j < length; j += 32) {\n                    const float w_j = 2.0f\n                        * (right_projection[j]\n                           - vectors[block][j] * diagonal_scalar);\n                    matrices[matrix_base\n                        + (long long)(support_start + row) * n\n                        + support_start + j]\n                        -= w_row * vectors[block][j] + u_row * w_j;\n                }\n            }\n            __syncthreads();\n\n            if (block + 1 >= block_count) {\n                // When the active range is an exact multiple of 63, one\n                // trailing scalar remains outside the final reflector.  It\n                // is an identity block, but the cross tile still needs the\n                // left/right action of H_k.  Omitting this case first shows\n                // up at output column 6 and then rapidly pollutes the chain.\n                const int tail_start = support_start + length;\n                if (tail_start < n) {\n                    if (warp == 0) {\n                        float dot = 0.0f;\n                        for (int j = lane; j < length; j += 32) {\n                            dot += matrices[matrix_base\n                                + (long long)tail_start * n\n                                + support_start + j] * vectors[block][j];\n                        }\n                        dot = warp_sum(dot);\n                        dot = __shfl_sync(0xffffffffu, dot, 0);\n                        for (int j = lane; j < length; j += 32) {\n                            const float updated = matrices[matrix_base\n                                + (long long)tail_start * n\n                                + support_start + j]\n                                - 2.0f * dot * vectors[block][j];\n                            matrices[matrix_base + (long long)tail_start * n\n                                + support_start + j] = updated;\n                            matrices[matrix_base\n                                + (long long)(support_start + j) * n\n                                + tail_start] = updated;\n                        }\n                    }\n                    __syncthreads();\n                }\n                continue;\n            }\n            const int next_start = support_start + bandwidth;\n            const int next_length = min(bandwidth, n - next_start);\n\n            // Both projections of the neighboring off-diagonal tile.  Read\n            // upper and lower copies row-wise so every transaction coalesces.\n            for (int row = warp; row < length; row += warps) {\n                float dot = 0.0f;\n                for (int j = lane; j < next_length; j += 32) {\n                    dot += matrices[matrix_base\n                        + (long long)(support_start + row) * n\n                        + next_start + j] * vectors[block + 1][j];\n                }\n                dot = warp_sum(dot);\n                if (lane == 0) right_projection[row] = dot;\n            }\n            for (int row = warp; row < next_length; row += warps) {\n                float dot = 0.0f;\n                for (int j = lane; j < length; j += 32) {\n                    dot += matrices[matrix_base\n                        + (long long)(next_start + row) * n\n                        + support_start + j] * vectors[block][j];\n                }\n                dot = warp_sum(dot);\n                if (lane == 0) left_projection[row] = dot;\n            }\n            __syncthreads();\n            if (warp == 0) {\n                float cross = 0.0f;\n                if (lane < length) {\n                    cross += vectors[block][lane] * right_projection[lane];\n                }\n                if (lane + 32 < length) {\n                    cross += vectors[block][lane + 32]\n                        * right_projection[lane + 32];\n                }\n                cross = warp_sum(cross);\n                if (lane == 0) scalar = cross;\n            }\n            __syncthreads();\n            const float cross_scalar = scalar;\n\n            for (int row = warp; row < length; row += warps) {\n                for (int j = lane; j < next_length; j += 32) {\n                    const float updated = matrices[matrix_base\n                        + (long long)(support_start + row) * n\n                        + next_start + j]\n                        - 2.0f * vectors[block][row] * left_projection[j]\n                        - 2.0f * right_projection[row] * vectors[block + 1][j]\n                        + 4.0f * vectors[block][row] * cross_scalar\n                            * vectors[block + 1][j];\n                    matrices[matrix_base\n                        + (long long)(support_start + row) * n\n                        + next_start + j] = updated;\n                }\n            }\n            for (int row = warp; row < next_length; row += warps) {\n                for (int j = lane; j < length; j += 32) {\n                    const float updated = matrices[matrix_base\n                        + (long long)(next_start + row) * n\n                        + support_start + j]\n                        - 2.0f * left_projection[row] * vectors[block][j]\n                        - 2.0f * vectors[block + 1][row] * right_projection[j]\n                        + 4.0f * vectors[block + 1][row] * cross_scalar\n                            * vectors[block][j];\n                    matrices[matrix_base\n                        + (long long)(next_start + row) * n\n                        + support_start + j] = updated;\n                }\n            }\n            __syncthreads();\n        }\n    }\n}\n'
TRIDIAG_NAME = 'tridiag_twisted256'
TRIDIAG_SOURCE = (
    _TRIDIAG_TWISTED512_SOURCE.replace('constexpr int N = 512;', 'constexpr int N = 256;')
    .replace('__launch_bounds__(512, 1)', '__launch_bounds__(256, 1)')
    .replace('tridiag_twisted512', TRIDIAG_NAME)
)
REPAIR_NAME = 'repair_twisted256_adjacent'
REPAIR_SOURCE = '\n#include <cooperative_groups.h>\nnamespace cg = cooperative_groups;\n\nextern "C" __global__ __cluster_dims__(4, 1, 1)\n__launch_bounds__(128, 1)\nvoid repair_twisted256_adjacent(\n    const float* __restrict__ input,\n    const float* __restrict__ values,\n    float* __restrict__ output,\n    int batch,\n    float gap_threshold) {\n  constexpr int N = 256;\n  constexpr int ROWS = 64;\n  constexpr int PITCH = 257;\n  cg::cluster_group cluster = cg::this_cluster();\n  const int rank = cluster.block_rank();\n  const int matrix = blockIdx.x >> 2;\n  const int tid = threadIdx.x;\n  if (matrix >= batch) return;\n  const int first_row = rank * ROWS;\n  const long long base = (long long)matrix * N * N;\n  extern __shared__ float storage[];\n  float* q = storage;\n  float* partial = q + ROWS * PITCH;\n  float* partial0 = cluster.map_shared_rank(partial, 0);\n\n  for (int index = tid; index < ROWS * N; index += blockDim.x) {\n    const int row = index / N;\n    const int column = index - row * N;\n    q[row * PITCH + column] =\n        input[base + (long long)(first_row + row) * N + column];\n  }\n  cluster.sync();\n\n  // Ordered adjacent MGS repairs the isolated inverse-iteration loss.  The\n  // gap gate keeps every rotation inside a numerically tight eigenspace.\n  for (int column = 1; column < N; ++column) {\n    const float gap = values[(long long)matrix * N + column]\n        - values[(long long)matrix * N + column - 1];\n    const float span = values[(long long)matrix * N + N - 1]\n        - values[(long long)matrix * N];\n    if (gap < gap_threshold * fmaxf(span, 1.0e-30f)) {\n      if (tid == 0) {\n        float dot = 0.0f;\n        for (int row = 0; row < ROWS; ++row)\n          dot += q[row * PITCH + column - 1]\n              * q[row * PITCH + column];\n        partial[0] = dot;\n      }\n      cluster.sync();\n      if (rank == 0 && tid == 0) {\n        float dot = 0.0f;\n        #pragma unroll\n        for (int owner = 0; owner < 4; ++owner) {\n          float* remote = cluster.map_shared_rank(partial, owner);\n          dot += remote[0];\n        }\n        partial[0] = dot;\n      }\n      cluster.sync();\n      const float dot = partial0[0];\n      const float inverse = rsqrtf(fmaxf(1.0f - dot * dot, 1.0e-12f));\n      if (tid < ROWS)\n        q[tid * PITCH + column] =\n            (q[tid * PITCH + column]\n             - dot * q[tid * PITCH + column - 1]) * inverse;\n      cluster.sync();\n    }\n  }\n\n  for (int index = tid; index < ROWS * N; index += blockDim.x) {\n    const int row = index / N;\n    const int column = index - row * N;\n    output[base + (long long)(first_row + row) * N + column] =\n        q[row * PITCH + column];\n  }\n}\n'
REPAIR_SHARED_BYTES = (64 * 257 + 1) * 4


def _e2021_direct_repair_cluster_source(source: str, rank_mask: int, sync_count: int):
    helper = '\ntemplate <typename T>\n__device__ __forceinline__ T* e2021_map_shared_rank(T* pointer, int rank) {\n  unsigned long long remote;\n  asm volatile("mapa.u64 %0, %1, %2;"\n               : "=l"(remote)\n               : "l"((unsigned long long)pointer), "r"(rank));\n  return reinterpret_cast<T*>(remote);\n}\n'
    rewrites = (
        ('#include <cooperative_groups.h>\n', helper),
        ('namespace cg = cooperative_groups;\n', ''),
        ('  cg::cluster_group cluster = cg::this_cluster();\n', ''),
        (
            '  const int rank = cluster.block_rank();',
            f"  const int rank = blockIdx.x & {rank_mask};",
        ),
        ('cluster.map_shared_rank(', 'e2021_map_shared_rank('),
        (
            'cluster.sync();',
            'asm volatile("barrier.cluster.arrive.aligned;" ::: "memory");\n  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");',
        ),
    )
    expected = 1, 1, 1, 1, 2, sync_count
    for (old, new), count in zip(rewrites, expected):
        if source.count(old) != count:
            raise RuntimeError('E2021 direct repair cluster PTX anchor changed')
        source = source.replace(old, new)
    return source


@memo(maxsize=1)
def _repair_kernel():
    source = _e2021_direct_repair_cluster_source(REPAIR_SOURCE, 3, 4)
    return CUDAKernel(_fast_nvrtc_compile(source, REPAIR_NAME), REPAIR_NAME)


@torch.no_grad()
def repair_twisted256_adjacent(
    q: torch.Tensor, values: torch.Tensor, *, gap_threshold: float = 0.001
):
    output = torch.empty_like(q)
    _repair_kernel().launch(
        grid=(q.shape[0] * 4, 1, 1),
        block=(128, 1, 1),
        shared_mem=REPAIR_SHARED_BYTES,
        args=(q, values, output, q.shape[0], gap_threshold),
    )
    return output


@torch.no_grad()
def dense_panel_backtransform(
    q: torch.Tensor,
    panels: list[tuple[int, torch.Tensor, torch.Tensor]],
    *,
    precision: str = 'high',
):
    if precision in ('highest', 'tf32') and q.is_contiguous():
        return dense_panel_backtransform_fused(q, panels, use_tf32=precision == 'tf32')
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(precision)
    try:
        for active_start, v, triangular in reversed(panels):
            active = q[:, active_start:, :]
            updated = active - v @ (triangular.mT @ (v.mT @ active))
            q = q.clone()
            q[:, active_start:, :] = updated
    finally:
        torch.set_float32_matmul_precision(previous)
    return q


@triton.jit
def _compact_wy_backtransform_kernel(
    q,
    panel,
    triangular,
    n: tl.constexpr,
    active_start,
    panel_rows,
    panel_batch_stride,
    panel_offset,
    panel_column_stride,
    panel_count,
    support_start,
    triangular_batch_stride,
    triangular_offset,
    panel_width: tl.constexpr,
    masked_support: tl.constexpr,
    projection_stages: tl.constexpr,
    block_rows: tl.constexpr,
    block_cols: tl.constexpr,
    use_tf32: tl.constexpr,
):
    batch = tl.program_id(0)
    tile_col = tl.program_id(1)
    rank = tl.arange(0, panel_width)
    cols = tile_col * block_cols + tl.arange(0, block_cols)
    column_mask = cols < n
    projection = tl.zeros((panel_width, block_cols), tl.float32)
    for current in tl.range(0, panel_rows, block_rows, num_stages=projection_stages):
        local_rows = current + tl.arange(0, block_rows)
        rows = active_start + local_rows
        panel_mask = (local_rows[None, :] < panel_rows) & (rank[:, None] < panel_count)
        if masked_support:
            panel_mask &= local_rows[None, :] >= support_start + rank[:, None]
        v_transpose = tl.load(
            panel
            + batch * panel_batch_stride
            + panel_offset
            + local_rows[None, :]
            + rank[:, None] * panel_column_stride,
            mask=panel_mask,
            other=0.0,
        )
        q_tile = tl.load(
            q + batch * n * n + rows[:, None] * n + cols[None, :],
            mask=(local_rows[:, None] < panel_rows) & column_mask[None, :],
            other=0.0,
        )
        if use_tf32:
            projection += tl.dot(v_transpose, q_tile, input_precision='tf32')
        else:
            projection += tl.dot(v_transpose, q_tile, input_precision='ieee')
    triangular_transpose = tl.load(
        triangular
        + batch * triangular_batch_stride
        + triangular_offset
        + rank[None, :] * panel_width
        + rank[:, None]
    )
    if use_tf32:
        transformed = tl.dot(triangular_transpose, projection, input_precision='tf32')
    else:
        transformed = tl.dot(triangular_transpose, projection, input_precision='ieee')
    for current in tl.range(0, panel_rows, block_rows):
        local_rows = current + tl.arange(0, block_rows)
        rows = active_start + local_rows
        panel_mask = (local_rows[:, None] < panel_rows) & (rank[None, :] < panel_count)
        if masked_support:
            panel_mask &= local_rows[:, None] >= support_start + rank[None, :]
        v = tl.load(
            panel
            + batch * panel_batch_stride
            + panel_offset
            + local_rows[:, None]
            + rank[None, :] * panel_column_stride,
            mask=panel_mask,
            other=0.0,
        )
        q_tile = tl.load(
            q + batch * n * n + rows[:, None] * n + cols[None, :],
            mask=(local_rows[:, None] < panel_rows) & column_mask[None, :],
            other=0.0,
        )
        if use_tf32:
            q_tile -= tl.dot(v, transformed, input_precision='tf32')
        else:
            q_tile -= tl.dot(v, transformed, input_precision='ieee')
        tl.store(
            q + batch * n * n + rows[:, None] * n + cols[None, :],
            q_tile,
            mask=(local_rows[:, None] < panel_rows) & column_mask[None, :],
        )


@triton.jit
def _householder_compact_t16_kernel(
    saved,
    triangular,
    n: tl.constexpr,
    panel_count_total: tl.constexpr,
    panel_width: tl.constexpr,
    block_rows: tl.constexpr,
    use_tf32: tl.constexpr = False,
):
    batch = tl.program_id(0)
    panel_id = tl.program_id(1)
    rank = tl.arange(0, panel_width)
    panel_start = panel_id * panel_width
    active = rank < tl.minimum(panel_width, n - 2 - panel_start)
    gram = tl.zeros((panel_width, panel_width), tl.float32)
    for current in tl.range(panel_start + 1, n, block_rows, num_stages=2):
        rows = current + tl.arange(0, block_rows)
        support = rows[None, :] > panel_start + rank[:, None]
        vectors = tl.load(
            saved + batch * n * n + (panel_start + rank[:, None]) * n + rows[None, :],
            mask=(rows[None, :] < n) & support & active[:, None],
            other=0.0,
        )
        if use_tf32:
            gram += tl.dot(vectors, tl.trans(vectors), input_precision='tf32')
        else:
            gram += tl.dot(vectors, tl.trans(vectors), input_precision='ieee')
    row = rank[:, None]
    column = rank[None, :]
    control = tl.where(row == column, 2.0, 0.0).to(tl.float32)
    for current_row in tl.static_range(panel_width - 1, -1, -1):
        gram_row = tl.sum(tl.where(row == current_row, gram, 0.0), axis=0)
        correction = tl.sum(
            tl.where(rank[:, None] > current_row, gram_row[:, None] * control, 0.0), axis=0
        )
        replacement = 2.0 * (rank == current_row).to(tl.float32) - 2.0 * correction
        control = tl.where(row == current_row, replacement[None, :], control)
    tl.store(
        triangular
        + batch * panel_count_total * panel_width * panel_width
        + panel_id * panel_width * panel_width
        + column * panel_width
        + row,
        control,
    )


@torch.no_grad()
def _tensor_wy_backtransform_saved_(
    vectors: torch.Tensor,
    saved: torch.Tensor,
    *,
    factor_warps: int = 4,
    block_cols: int = 64,
    use_tf32: bool | None = None,
):
    batch, n, _ = vectors.shape
    panel_width = 32
    panel_total = (n - 2 + panel_width - 1) // panel_width
    triangular = torch.empty(
        (batch, panel_total, panel_width, panel_width), device=vectors.device, dtype=vectors.dtype
    )
    _householder_compact_t16_kernel[batch, panel_total](
        saved,
        triangular,
        n,
        panel_total,
        panel_width=panel_width,
        block_rows=32,
        num_warps=factor_warps,
        num_stages=2,
    )
    for panel_id in range(panel_total - 1, -1, -1):
        panel_start = panel_id * panel_width
        panel_count = min(panel_width, n - 2 - panel_start)
        active_start = panel_start + 1
        panel_rows = n - active_start
        _compact_wy_backtransform_kernel[batch, triton.cdiv(n, block_cols)](
            vectors,
            saved,
            triangular,
            n,
            active_start,
            panel_rows,
            n * n,
            panel_start * n + active_start,
            n,
            panel_count,
            0,
            panel_total * panel_width * panel_width,
            panel_id * panel_width * panel_width,
            panel_width=panel_width,
            masked_support=True,
            projection_stages=1,
            block_rows=32,
            block_cols=block_cols,
            use_tf32=n in (256, 320) if use_tf32 is None else use_tf32,
            num_warps=4,
            num_stages=1,
        )
    return vectors


@torch.no_grad()
def _e1762_tensor_wy_apply_saved_(
    vectors: torch.Tensor,
    saved: torch.Tensor,
    triangular: torch.Tensor,
    *,
    block_cols: int = 64,
    use_tf32: bool | None = None,
):
    batch, n, _ = vectors.shape
    panel_width = 32
    panel_total = triangular.shape[1]
    for panel_id in range(panel_total - 1, -1, -1):
        panel_start = panel_id * panel_width
        panel_count = min(panel_width, n - 2 - panel_start)
        active_start = panel_start + 1
        panel_rows = n - active_start
        _compact_wy_backtransform_kernel[batch, triton.cdiv(n, block_cols)](
            vectors,
            saved,
            triangular,
            n,
            active_start,
            panel_rows,
            n * n,
            panel_start * n + active_start,
            n,
            panel_count,
            0,
            panel_total * panel_width * panel_width,
            panel_id * panel_width * panel_width,
            panel_width=panel_width,
            masked_support=True,
            projection_stages=1,
            block_rows=32,
            block_cols=block_cols,
            use_tf32=n in (256, 320) if use_tf32 is None else use_tf32,
            num_warps=4,
            num_stages=1,
        )
    return vectors


@torch.no_grad()
def dense_panel_backtransform_fused(
    q: torch.Tensor,
    panels: list[tuple[int, torch.Tensor, torch.Tensor]],
    *,
    block_cols: int = 32,
    use_tf32: bool = False,
):
    n = q.shape[-1]
    block_rows = 64 if use_tf32 else 32
    replay_warps = 2 if use_tf32 else 4
    for active_start, panel, triangular in reversed(panels):
        panel_rows = n - active_start
        _compact_wy_backtransform_kernel[q.shape[0], triton.cdiv(n, block_cols)](
            q,
            panel,
            triangular,
            n,
            active_start,
            panel_rows,
            panel_rows * 32,
            0,
            panel_rows,
            32,
            0,
            32 * 32,
            0,
            panel_width=32,
            masked_support=False,
            projection_stages=2,
            block_rows=block_rows,
            block_cols=block_cols,
            use_tf32=use_tf32,
            num_warps=replay_warps,
            num_stages=2,
        )
    return q


@triton.jit
def _compact_matrix_panel_kernel(
    matrix,
    panel,
    output,
    n: tl.constexpr,
    active_start,
    panel_rows,
    block_m: tl.constexpr,
    block_k: tl.constexpr,
    use_tf32x3: tl.constexpr,
):
    batch = tl.program_id(0)
    tile_m = tl.program_id(1)
    rows = tile_m * block_m + tl.arange(0, block_m)
    cols = tl.arange(0, 32)
    accumulator = tl.zeros((block_m, 32), tl.float32)
    for current_k in tl.range(active_start, n, block_k):
        inner = current_k + tl.arange(0, block_k)
        a = tl.load(
            matrix + batch * n * n + rows[:, None] * n + inner[None, :],
            mask=(rows[:, None] < n) & (inner[None, :] < n),
            other=0.0,
        )
        local = inner - active_start
        v = tl.load(
            panel + batch * panel_rows * 32 + local[:, None] + cols[None, :] * panel_rows,
            mask=(local[:, None] >= 0) & (local[:, None] < panel_rows),
            other=0.0,
        )
        if use_tf32x3:
            accumulator += tl.dot(a, v, input_precision='tf32x3')
        else:
            accumulator += tl.dot(a, v, input_precision='tf32')
    tl.store(
        output + batch * n * 32 + rows[:, None] * 32 + cols[None, :],
        accumulator,
        mask=rows[:, None] < n,
    )


@triton.jit
def _compact_companion_kernel(
    product,
    panel,
    triangular,
    output,
    n: tl.constexpr,
    active_start,
    panel_rows,
    block_m: tl.constexpr,
    block_k: tl.constexpr,
):
    batch = tl.program_id(0)
    tile_m = tl.program_id(1)
    rows = tile_m * block_m + tl.arange(0, block_m)
    rank = tl.arange(0, 32)
    h = tl.zeros((32, 32), tl.float32)
    for current_k in tl.range(0, panel_rows, block_k):
        inner = current_k + tl.arange(0, block_k)
        v = tl.load(
            panel + batch * panel_rows * 32 + inner[None, :] + rank[:, None] * panel_rows,
            mask=inner[None, :] < panel_rows,
            other=0.0,
        )
        p = tl.load(
            product + batch * n * 32 + (active_start + inner[:, None]) * 32 + rank[None, :],
            mask=inner[:, None] < panel_rows,
            other=0.0,
        )
        h += tl.dot(v, p, input_precision='ieee')
    t = tl.load(triangular + batch * 32 * 32 + rank[:, None] * 32 + rank[None, :])
    correction = tl.dot(t, h, input_precision='ieee')
    correction = tl.dot(correction, tl.trans(t), input_precision='ieee')
    p_rows = tl.load(
        product + batch * n * 32 + rows[:, None] * 32 + rank[None, :],
        mask=rows[:, None] < n,
        other=0.0,
    )
    y = tl.dot(p_rows, tl.trans(t), input_precision='ieee')
    local_rows = rows - active_start
    v_rows = tl.load(
        panel + batch * panel_rows * 32 + local_rows[:, None] + rank[None, :] * panel_rows,
        mask=(local_rows[:, None] >= 0) & (local_rows[:, None] < panel_rows),
        other=0.0,
    )
    companion = y - 0.5 * tl.dot(v_rows, correction, input_precision='ieee')
    tl.store(
        output + batch * n * 32 + rows[:, None] * 32 + rank[None, :],
        companion,
        mask=rows[:, None] < n,
    )


@triton.jit
def _compact_control_once_kernel(
    product,
    panel,
    triangular,
    control,
    n: tl.constexpr,
    active_start,
    panel_rows,
    block_k: tl.constexpr,
):
    batch = tl.program_id(0)
    rank = tl.arange(0, 32)
    h = tl.zeros((32, 32), tl.float32)
    for current_k in tl.range(0, panel_rows, block_k):
        inner = current_k + tl.arange(0, block_k)
        v = tl.load(
            panel + batch * panel_rows * 32 + inner[None, :] + rank[:, None] * panel_rows,
            mask=inner[None, :] < panel_rows,
            other=0.0,
        )
        p = tl.load(
            product + batch * n * 32 + (active_start + inner[:, None]) * 32 + rank[None, :],
            mask=inner[:, None] < panel_rows,
            other=0.0,
        )
        h += tl.dot(v, p, input_precision='ieee')
    t = tl.load(triangular + batch * 32 * 32 + rank[:, None] * 32 + rank[None, :])
    correction = tl.dot(t, h, input_precision='ieee')
    correction = tl.dot(correction, tl.trans(t), input_precision='ieee')
    tl.store(control + batch * 32 * 32 + rank[:, None] * 32 + rank[None, :], correction)
