# Match Ubuntu PCL's SSE allocation ABI; Eigen 3.3 still uses 32-byte dynamic
# allocation under AVX even when EIGEN_MAX_ALIGN_BYTES is set to 16.
add_compile_options(-march=x86-64)
