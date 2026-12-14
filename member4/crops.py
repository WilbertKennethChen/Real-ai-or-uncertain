"""Training-only geometry. No held-out image may select a crop using a mask."""
from PIL import Image, ImageOps
import numpy as np


def label(subtype, changed, valid, *, trusted=False, preserved=False):
    if not 0 <= changed <= valid:
        raise ValueError("invalid support")
    if not valid:
        return None
    if subtype in ("genuine_photo", "genuine_scan"):
        return 0
    if subtype in ("generated_photo", "generated_document"):
        return 1
    if subtype not in ("edited_document", "edited_photo"):
        raise ValueError(subtype)
    if not trusted:
        return None
    if changed * 200 >= valid:
        return 1
    return 0 if not changed and preserved else None


def support(mask, view):
    if mask.size != view.original_size:
        raise ValueError("orientation or size mismatch")
    m = mask.resize(view.resized_size, Image.Resampling.NEAREST)
    tile = ImageOps.expand(m, view.padding).crop(view.working_box)
    valid = ImageOps.expand(Image.new("L", m.size, 1), view.padding).crop(view.working_box)
    return np.count_nonzero(tile), np.count_nonzero(valid)


def native_box(mask):
    """Anchor to a real support pixel nearest the median scanline, even for holes."""
    a = np.asarray(mask) != 0
    counts = a.sum(axis=1).cumsum()
    if not counts[-1]:
        return None
    y = int(counts.searchsorted((counts[-1]+1)//2))
    xs = np.flatnonzero(a[y])
    x = int(xs[len(xs)//2])
    left, top = [max(0, min(c-112, n-224)) for c,n in zip((x,y),mask.size)]
    return left, top, min(left+224,mask.width), min(top+224,mask.height)


def local_labeler(row, view, mask, *, approved=False, preserved=False):
    if row["split"] != "train":
        raise ValueError("training only")
    if mask is None or row.get("mask_type") == "bbox" or not approved:
        return None
    return label(row["subtype"], *support(mask,view), trusted=True, preserved=preserved)


def paired_view(original, edit, mask, row, *, arm, epoch, approved=False):
    """Return matched (original, edit, view type). Inputs are oriented PIL images."""
    from src.patch_extraction import build_local_views
    from src.preprocessing import build_global_view, ImageView, resize_and_pad
    if arm not in ("grid", "mixture") or epoch < 0:
        raise ValueError("invalid experiment")
    if row["split"] != "train" or original.size != edit.size:
        raise ValueError("expected a matching training pair")
    def fallback():
        return build_global_view(original), build_global_view(edit), "global"
    if not approved or mask is None or row.get("mask_type") == "bbox":
        return fallback()
    if mask.size != edit.size or not mask.getbbox():
        return fallback()
    if arm=="mixture" and epoch%2==0:
        box = native_box(mask)
        tile = mask.crop(box)
        if label(row["subtype"],np.count_nonzero(tile),tile.width*tile.height,trusted=True)==1:
            def view(image):
                crop=image.crop(box)
                padded,pad=resize_and_pad(crop,crop.size)
                # The native crop is its own coordinate frame.
                return ImageView(padded,(0,0,224,224),crop.size,crop.size,pad)
            return view(original),view(edit),"native"
    views=build_local_views(edit)
    eligible=[i for i,v in enumerate(views)
              if local_labeler(row,v,mask,approved=approved)==1]
    if not eligible:
        return fallback()
    i=eligible[(epoch//2)%len(eligible)]
    return build_local_views(original)[i],views[i],"grid"
