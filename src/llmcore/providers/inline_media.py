"""Conversion for the canonical local inline image representation."""


def inline_image_data_url(image) -> str | None:
    if not isinstance(image, dict):
        return None
    data, media = image.get("data"), image.get("media_type")
    if isinstance(data, str) and data and isinstance(media, str) and media.startswith("image/"):
        return f"data:{media};base64,{data}"
    return None
