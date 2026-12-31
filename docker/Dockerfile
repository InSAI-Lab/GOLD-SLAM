ARG BASE_IMAGE=nvidia/cuda:12.8.1-cudnn-devel-ubuntu20.04
FROM ${BASE_IMAGE}

USER root

ARG USER_UID=1000
ARG USER_GID=1000
ARG UBUNTU_MIRROR=https://archive.ubuntu.com/ubuntu
ARG UBUNTU_SECURITY_MIRROR=https://security.ubuntu.com/ubuntu
ARG MINICONDA_VERSION=py310_25.1.1-2
ARG MINICONDA_SHA256=7f298109ab95b5436632973a04189a125282cc948f1dd1b03fa9cb6c71443915

ENV DEBIAN_FRONTEND=noninteractive \
    TZ=Asia/Shanghai \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:/opt/ros/noetic/bin:${PATH} \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    CUDA_HOME=/usr/local/cuda \
    MAX_JOBS=2

RUN printf 'Acquire::Retries "3";\n' > /etc/apt/apt.conf.d/80-retries
RUN sed -i \
        -e "s|http://archive.ubuntu.com/ubuntu|${UBUNTU_MIRROR}|g" \
        -e "s|http://security.ubuntu.com/ubuntu|${UBUNTU_SECURITY_MIRROR}|g" \
        /etc/apt/sources.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential ca-certificates cmake curl git gnupg2 lsb-release \
        ninja-build pkg-config python3 python3-pip python3-dev \
        libboost-all-dev libceres-dev libeigen3-dev libgoogle-glog-dev \
        libglew-dev libgl1 libglib2.0-0 libglfw3-dev libopencv-dev \
        libpcl-dev libsuitesparse-dev libtbb-dev \
        libapr1-dev libaprutil1-dev \
    && rm -rf /var/lib/apt/lists/*

# ROS Noetic is installed from the official ROS repository, not from the
# host. This keeps the runtime and catkin dependency graph reproducible.
RUN curl -fsSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
        | gpg --dearmor -o /usr/share/keyrings/ros-archive-keyring.gpg \
    && echo "deb [signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros/ubuntu focal main" \
        > /etc/apt/sources.list.d/ros1.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        ros-noetic-ros-base python3-catkin-tools python3-rosdep \
        python3-vcstool ros-noetic-cv-bridge ros-noetic-eigen-conversions \
        ros-noetic-pcl-ros ros-noetic-rosbag ros-noetic-tf python3-yaml python3-psutil \
    && rm -rf /var/lib/apt/lists/*

# Use one Python/Torch installation for both CMake's torch.cmake and runtime.
RUN set -e; if [ ! -x /opt/venv/bin/python ]; then \
        curl --fail --location --retry 5 --output /tmp/miniconda.sh \
          "https://repo.anaconda.com/miniconda/Miniconda3-${MINICONDA_VERSION}-Linux-x86_64.sh"; \
        echo "${MINICONDA_SHA256}  /tmp/miniconda.sh" | sha256sum --check --strict; \
        bash /tmp/miniconda.sh -b -p /opt/venv; \
        rm /tmp/miniconda.sh; \
    fi \
    && if ! python -c 'import torch' >/dev/null 2>&1; then \
        python -m pip install --no-cache-dir --upgrade pip setuptools wheel cmake==3.31.10 \
        && python -m pip install --no-cache-dir torch==2.7.1 torchvision==0.22.1 \
             --index-url https://download.pytorch.org/whl/cu128; \
    fi

# Sophus and robin-map are not consistently available through Ubuntu 20.04
# packages, so install their CMake packages explicitly.
RUN git config --global http.version HTTP/1.1 \
    && for attempt in 1 2 3 4 5; do \
         git clone --quiet https://github.com/strasdat/Sophus.git /tmp/Sophus && break; \
         rm -rf /tmp/Sophus; \
         echo "Sophus clone attempt ${attempt} failed; retrying" >&2; \
         sleep 2; \
       done \
    && test -d /tmp/Sophus/.git \
    && cd /tmp/Sophus \
    && git checkout --quiet a621ff \
    && sed -i \
         -e 's/unit_complex_\.real() = 1\.;/unit_complex_.real(1.);/' \
         -e 's/unit_complex_\.imag() = 0\.;/unit_complex_.imag(0.);/' \
         sophus/so2.cpp \
    && cmake -S . -B build -GNinja -DCMAKE_BUILD_TYPE=Release \
         -DBUILD_SOPHUS_TESTS=OFF -DCMAKE_INSTALL_PREFIX=/usr/local \
    && cmake --build build --target install -j"${MAX_JOBS}" \
    && for attempt in 1 2 3 4 5; do \
         git clone --quiet https://github.com/Tessil/robin-map.git /tmp/robin-map && break; \
         rm -rf /tmp/robin-map; \
         echo "robin-map clone attempt ${attempt} failed; retrying" >&2; \
         sleep 2; \
       done \
    && test -d /tmp/robin-map/.git \
    && git -C /tmp/robin-map checkout --quiet 188c45569cc2a5dd768077c193830b51d33a5020 \
    && cmake -S /tmp/robin-map -B /tmp/robin-map/build -GNinja \
         -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/usr/local \
    && cmake --build /tmp/robin-map/build --target install -j"${MAX_JOBS}" \
    && rm -rf /tmp/Sophus /tmp/robin-map


ARG GOLD_WITH_TENSORRT=OFF
ARG TENSORRT_VERSION=10.9.0.34-1+cuda12.8

ENV DEBIAN_FRONTEND=noninteractive \
    CUDA_HOME=/usr/local/cuda \
    PATH=/opt/venv/bin:/opt/ros/noetic/bin:${PATH}

# DAP uses PyTorch. TensorRT is only needed by the optional inherited SPNet path.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       libffi-dev libyaml-cpp-dev python3-empy python3-pycryptodome \
    && case "${GOLD_WITH_TENSORRT}" in \
       ON) apt-get install -y --no-install-recommends \
         "libnvinfer10=${TENSORRT_VERSION}" \
         "libnvinfer-lean10=${TENSORRT_VERSION}" \
         "libnvinfer-dispatch10=${TENSORRT_VERSION}" \
         "libnvinfer-plugin10=${TENSORRT_VERSION}" \
         "libnvinfer-vc-plugin10=${TENSORRT_VERSION}" \
         "libnvonnxparsers10=${TENSORRT_VERSION}" \
         "libnvinfer-headers-dev=${TENSORRT_VERSION}" \
         "libnvinfer-headers-plugin-dev=${TENSORRT_VERSION}" \
         "libnvinfer-bin=${TENSORRT_VERSION}" ;; \
       OFF) ;; \
       *) echo 'GOLD_WITH_TENSORRT must be ON or OFF' >&2; exit 2 ;; \
       esac \
    && rm -rf /var/lib/apt/lists/*
ENV GOLD_WITH_TENSORRT=${GOLD_WITH_TENSORRT}

RUN python -m pip install --no-cache-dir \
    "empy==3.3.4" catkin_pkg rospkg

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       ros-noetic-cv-bridge \
       ros-noetic-eigen-conversions \
       ros-noetic-geometry-msgs \
       ros-noetic-image-transport \
       ros-noetic-nav-msgs \
       ros-noetic-pcl-conversions \
       ros-noetic-pcl-ros \
       ros-noetic-roslib \
       ros-noetic-rviz \
       ros-noetic-sensor-msgs \
       ros-noetic-tf \
       ros-noetic-tf-conversions \
    && rm -rf /var/lib/apt/lists/*

RUN apt-get update \
    && apt-get install -y --no-install-recommends libglm-dev \
    && rm -rf /var/lib/apt/lists/*


RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ffmpeg \
        python3-gnupg \
        python3-pip \
        ros-noetic-rviz \
        x11-utils \
        xvfb \
    && python3 -m pip install --no-cache-dir pycryptodomex \
    && rm -rf /var/lib/apt/lists/*

# Python modules used by DAP inference, dataset preparation and evaluation.
RUN /opt/venv/bin/python -m pip install --no-cache-dir \
    numpy==1.26.4 opencv-python-headless==4.11.0.86 scipy==1.15.3 \
    pillow==11.3.0 PyYAML==6.0.3 einops==0.8.1 termcolor==3.1.0 \
    lpips==0.1.4 plyfile==1.1.3 matplotlib==3.10.9 rosbags==0.10.11 psutil==7.0.0


RUN groupadd --gid "${USER_GID}" dev \
    && useradd --uid "${USER_UID}" --gid dev --create-home --shell /bin/bash dev \
    && mkdir -p /workspace /home/dev/.cache \
    && chown -R dev:dev /workspace /home/dev/.cache
COPY docker/entrypoint.sh /usr/local/bin/gold-entrypoint
RUN chmod +x /usr/local/bin/gold-entrypoint \
    && printf '%s\n' 'source /opt/ros/noetic/setup.bash' \
       '[[ -f /workspace/build/ros/devel/setup.bash ]] && source /workspace/build/ros/devel/setup.bash' \
       'cd /workspace' >> /home/dev/.bashrc \
    && chown dev:dev /home/dev/.bashrc
USER dev
WORKDIR /workspace
ENTRYPOINT ["/usr/local/bin/gold-entrypoint"]
CMD ["bash"]
