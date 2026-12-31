find_path(Sophus_INCLUDE_DIRS sophus/se3.h PATHS /usr/local/include)
find_library(Sophus_LIBRARIES Sophus PATHS /usr/local/lib)
include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(Sophus DEFAULT_MSG Sophus_INCLUDE_DIRS Sophus_LIBRARIES)
