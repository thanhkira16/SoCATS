# Thumbnail features

One row per video ID. A SHA-256 digest identifies the original JPEG. Measurements and the frozen image embedding are computed once per distinct digest. The values describe the archived image. A video's publication date does not establish when the artwork was first displayed.

## Handcrafted measurements

Coordinates below use the full image stretched to 224 × 224 by Pillow bicubic interpolation. RGB values and grayscale luminance Y are scaled to [0,1] unless noted. Luminance uses OpenCV RGB-to-gray; q05 and q95 are its 5th and 95th percentiles.

| Fields | Definition |
| --- | --- |
| image_width, image_height, aspect_ratio | Original JPEG dimensions in pixels and width divided by height. |
| sharpness, blur_level | Variance of the OpenCV 1-pixel-kernel Laplacian of 8-bit grayscale, and 1/(1+variance). The latter is a deterministic transform of the former. |
| dynamic_range, contrast | q95−q05, and (q95−q05)/(q95+q05), set to zero for a zero denominator. |
| center_saliency, visual_balance | Per-pixel saliency is Euclidean CIELAB distance from the frame mean. Center saliency is the fraction of total distance in the central 112 × 112 square. Balance is 1−abs(left sum−right sum)/total. For zero total, use 0.25 and 1. |
| symmetry, foreground_ratio | 1−mean absolute luminance difference to the horizontal reflection. Foreground is the fraction above Otsu's threshold on the saliency map rescaled to 0–255. This is a color-contrast proxy. |
| face_count, face_area_ratio | Count and union area fraction of OpenCV frontal-face Haar boxes on the grayscale frame (default frontal-face cascade, scale factor 1.1, five neighbors, minimum size 24 × 24). |
| mean_brightness, brightness_std, mean_saturation | Luminance mean and population standard deviation, and mean OpenCV HSV saturation divided by 255. |
| colorfulness | Let a=R−G, b=(R+G)/2−B. The measure is hypot(sd(a),sd(b))+0.3 hypot(mean(a),mean(b)), with RGB in [0,1]. |
| dark_pixel_ratio, bright_pixel_ratio | Fraction with Y strictly below 0.2 or above 0.8. |
| edge_density, image_entropy | Fraction of nonzero Canny edge pixels (8-bit thresholds 100,200), and Shannon entropy in bits of the 256-bin grayscale histogram. |
| text_region_count, text_area_ratio, text_background_contrast | Tesseract sparse-text mode 11 with English weights on a 640-pixel-wide RGB image, aspect ratio preserved. Keep nonempty word boxes with confidence ≥50. Count boxes and measure their union fraction. Contrast is the absolute difference of mean normalized luminance inside the union and in its surrounding 3-pixel ring. Contrast is missing without a usable ring; a valid image with zero detections has zero count and area. These are OCR box proxies. They depend on script, font and detection coverage. |

## Semantic features and weekly panels

CLIP uses a separate 224 × 224 aspect-preserving center crop and frozen ViT-B/32 image encoder. Each output vector is normalized to unit length. PCA uses distinct eligible training video IDs and is refit for each expanding evaluation. Exported clip_pc_01 through clip_pc_16 use the main training partition.

A song receives image features only for an unambiguous video match with a decoded JPEG and recorded publication no later than the forecast origin. Artist weighted_* columns average each observed descriptor across current songs, weighting by their current chart score and renormalizing for each descriptor. valid_thumbnails and thumbnail_coverage record the number and fraction of covered songs. visual_diversity is the mean cosine distance between their original CLIP vectors, missing with fewer than two covered songs. Models impute unavailable numerical descriptors using training medians.

## Extraction environment

Tested with Python 3.12, OpenCV headless 4.11.0.86, Pillow 13.0.0, NumPy 2.5.5, ONNX Runtime 1.32.0 and Tesseract 5.4.0. The English traineddata SHA-256 was 7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2. The extraction used archived JPEGs, a private manifest, the [pinned CLIP encoder](https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/6b7c523703ae26e39be4b03774966f8571c7f523/onnx/vision_model_quantized.onnx), and the Tesseract OCR engine. The extractor checks the encoder digest. Individual images, descriptors, embeddings and lookup records are withheld.

## Uploader channels at the credited-artist level

Each artist window lists the distinct YouTube uploader channel IDs linked to its origin songs (pipe-delimited), their count, and the number and fraction of origin songs with eligible links. Both recorded video publication dates must be on or before the origin. Channel links are independent of image availability. A credited byline may map to several channels and a label channel may serve several bylines.

The snapshot_mean fields for subscribers, total views and video count average available values once per distinct linked channel. The field-specific snapshot_n columns report how many channels contributed. Missing observations have zero support and a missing mean. The latest included collection timestamp is in UTC. The channel lookup contains approximate-count flags. These are uploader statistics collected on 21 November 2026, after the test period. The retrospective artist comparison uses channel count, song coverage and log(1 + x) for each of the three observed means. The benchmark checkpoints and chart-only consistency analysis exclude these snapshots.
