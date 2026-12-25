import numpy as np
from ultralytics import YOLO


class YOLOSegmenter:
    def __init__(self, model_path="yolo11n-seg.pt"):
        self.model = YOLO(model_path)

    def segment(self, image):
        # retina_masks returns masks in original image coordinates; resizing the
        # letterboxed mask (padding included) misaligned it with the image.
        result = self.model(image, verbose=False, retina_masks=True)[0]

        instances = []

        if result.boxes is None:
            return instances

        masks = None

        if result.masks is not None:
            masks = result.masks.data.cpu().numpy()

        image_height, image_width = image.shape[:2]

        for index, box in enumerate(result.boxes):
            class_id = int(box.cls.item())
            confidence = float(box.conf.item())
            bbox = box.xyxy[0].tolist()

            mask = None

            if masks is not None and index < len(masks):
                mask = masks[index] > 0.5

                assert mask.shape == (image_height, image_width)

            instances.append(
                {
                    "instance_id": index,
                    "class_id": class_id,
                    "class_name": self.model.names[class_id],
                    "confidence": confidence,
                    "bbox": bbox,
                    "mask": mask
                }
            )

        return instances