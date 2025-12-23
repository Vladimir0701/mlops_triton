import numpy as np
import triton_python_backend_utils as pb_utils


class TritonPythonModel:
    """
    Простая сегментация:
    - берём изображение FP32 [B,3,640,640] (0..1)
    - считаем grayscale = mean по каналам
    - mask = grayscale > 0.5
    - возвращаем mask uint8 и area (число пикселей маски)
    """

    def initialize(self, args):
        # можно хранить параметры, но нам не нужно
        self.thresh = 0.5

    def execute(self, requests):
        responses = []

        for request in requests:
            inp = pb_utils.get_input_tensor_by_name(request, "images")
            x = inp.as_numpy()  # ожидаем [B,3,640,640] float32

            if x.ndim != 4 or x.shape[1] != 3 or x.shape[2] != 640 or x.shape[3] != 640:
                raise pb_utils.TritonModelException(
                    f"Bad input shape for 'images': got {x.shape}, expected [B,3,640,640]"
                )

            # grayscale: [B,640,640]
            gray = x.mean(axis=1)

            # binary mask: [B,1,640,640]
            mask = (gray > self.thresh).astype(np.uint8)[:, None, :, :]

            # area: [B,1]
            area = mask.sum(axis=(2, 3), dtype=np.int32)  # [B,1]

            out_mask = pb_utils.Tensor("mask", mask)
            out_area = pb_utils.Tensor("area", area)

            responses.append(pb_utils.InferenceResponse(output_tensors=[out_mask, out_area]))

        return responses