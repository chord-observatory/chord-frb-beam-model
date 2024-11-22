# Build Command
# docker build -t chimefrb/beam-model-data -f data.Dockerfile .

# Note: This build assumes, that beam model data files are present
# in the beam_model/bm_data directory. If you do not have these files,
# do not build this image. Instead, download the files from chimefrb/beam-model-data
# docker image.
# docker run --rm -v /path/to/where/download/data:/destination chimefrb/beam-model-data

# Alternatively, you can build the image with the data files with the following command
# in your project's Dockerfile
# COPY --from=chimefrb/beam-model-data /data /path/to/where/data/should/be

FROM alpine:latest as base

WORKDIR /data
COPY beam_model/bm_data/beam_XX_v1.h5 .
COPY beam_model/bm_data/beam_YY_v1.h5 .
COPY beam_model/bm_data/beam_v1_SVD_XX.h5 .
COPY beam_model/bm_data/beam_v1_SVD_YY.h5 .
COPY beam_model/bm_data/beam_v1_SVD_diff_XX.h5 .
COPY beam_model/bm_data/beam_v1_SVD_diff_YY.h5 .
COPY beam_model/bm_data/primary_power_beam.npz .

CMD ["cp" , "*.*", "/destination/"]