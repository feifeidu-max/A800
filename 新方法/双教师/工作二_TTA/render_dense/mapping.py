"""N20 fixed RGB preprocessing and label-free point/patch pooling; NumPy only."""
import numpy as np

HEIGHT, WIDTH, PATCH = 480, 640, 14
PAD_BOTTOM, PAD_RIGHT, GRID_ROWS, GRID_COLS = 10, 4, 35, 46
TOKEN_COUNT, CHANNELS = GRID_ROWS*GRID_COLS, 384


def require(ok, message):
    if not bool(ok):
        raise ValueError(message)


def preprocess(rgb):
    """Black-pad original uint8 RGB; no resize, crop, fill, or feature L2."""
    rgb = np.asarray(rgb)
    require(rgb.shape == (HEIGHT, WIDTH, 3) and rgb.dtype == np.uint8,
            "rgb must be uint8[480,640,3] in RGB channel order")
    padded = np.zeros((HEIGHT+PAD_BOTTOM, WIDTH+PAD_RIGHT, 3), dtype=np.uint8)
    padded[:HEIGHT, :WIDTH] = rgb
    value = padded.astype(np.float32)/np.float32(255)
    value = (value-np.asarray((.485,.456,.406), np.float32))/np.asarray((.229,.224,.225), np.float32)
    result = np.ascontiguousarray(value.transpose(2,0,1)[None])
    require(result.shape == (1,3,490,644) and np.isfinite(result).all(), "invalid normalized RGB")
    return result


def build_mapping(owner_id, valid, num_points=237895):
    """Lexicographically sorted (point_id, row-major patch_id) CSR, without pixels."""
    owner, valid = np.asarray(owner_id), np.asarray(valid)
    require(owner.shape == valid.shape == (HEIGHT, WIDTH), "owner/valid must have original image shape")
    require(owner.dtype.kind in "iu" and owner.dtype.kind != "b", "owner must be integer")
    require(valid.dtype == np.bool_, "valid must be boolean")
    require(isinstance(num_points,(int,np.integer)) and not isinstance(num_points,(bool,np.bool_)) and num_points > 0,
            "num_points must be a positive integer")
    require(np.array_equal(valid, owner >= 0), "valid must exactly equal owner>=0")
    require(np.all(owner[~valid] == -1), "invalid owner must be exactly -1")
    require(np.all(owner[valid] < num_points), "valid owner outside original point range")
    v,u = np.nonzero(valid)
    pixel_owner = owner[v,u].astype(np.int64)
    pixel_patch = (v//PATCH*GRID_COLS+u//PATCH).astype(np.int64)
    if len(pixel_owner):
        pairs = np.unique(np.column_stack((pixel_owner,pixel_patch)), axis=0)
        visible, pair_row, count = np.unique(pairs[:,0], return_inverse=True, return_counts=True)
        patch = pairs[:,1].astype(np.int64)
    else:
        visible = np.empty(0,np.int64); pair_row = np.empty(0,np.int64)
        count = np.empty(0,np.int64); patch = np.empty(0,np.int64)
    visible = visible.astype(np.int64); pair_row = pair_row.astype(np.int64); count = count.astype(np.int64)
    offsets = np.r_[np.int64(0), np.cumsum(count, dtype=np.int64)]
    patch_count = np.bincount(patch, minlength=TOKEN_COUNT).astype(np.int64)
    return dict(visible_point_id=visible, patch_offsets=offsets, patch_index=patch.copy(),
                point_patch_count=count, pair_point_row=pair_row, pair_point_id=visible[pair_row],
                pair_patch_index=patch.copy(), patch_point_count=patch_count,
                valid_pixel_count=np.asarray(len(pixel_owner),np.int64), visible_point_count=np.asarray(len(visible),np.int64),
                valid_patch_count=np.asarray(np.count_nonzero(patch_count),np.int64), pair_count=np.asarray(len(patch),np.int64),
                single_patch_point_count=np.asarray(np.count_nonzero(count == 1),np.int64),
                num_points=np.asarray(num_points,np.int64), image_height=np.asarray(HEIGHT,np.int64), image_width=np.asarray(WIDTH,np.int64),
                padding_right=np.asarray(PAD_RIGHT,np.int64), padding_bottom=np.asarray(PAD_BOTTOM,np.int64),
                patch_size=np.asarray(PATCH,np.int64), grid_rows=np.asarray(GRID_ROWS,np.int64), grid_cols=np.asarray(GRID_COLS,np.int64))


def pool_tokens(tokens, mapping):
    """Average each point's distinct patches in float64, then cast to float32."""
    tokens = np.asarray(tokens)
    require(tokens.shape == (TOKEN_COUNT,CHANNELS) and tokens.dtype == np.float32,
            "tokens must be float32[1610,384]")
    require(np.isfinite(tokens).all(), "nonfinite patch token")
    visible = np.asarray(mapping["visible_point_id"]); offsets = np.asarray(mapping["patch_offsets"])
    patch = np.asarray(mapping["patch_index"]); count = np.asarray(mapping["point_patch_count"])
    for value in (visible,offsets,patch,count):
        require(value.dtype == np.int64 and value.ndim == 1, "CSR arrays must be one-dimensional int64")
    require(offsets.shape == (len(visible)+1,) and count.shape == visible.shape and offsets[0] == 0
            and offsets[-1] == len(patch) and np.array_equal(np.diff(offsets),count), "invalid CSR offsets/count")
    require(np.all(np.diff(visible) > 0) and np.all((visible >= 0)&(visible < int(mapping["num_points"]))),
            "visible point IDs must be sorted unique in range")
    require(np.all(count > 0) and np.all((patch >= 0)&(patch < TOKEN_COUNT)), "invalid point patch count/range")
    if not len(visible):
        require(len(patch) == 0, "empty visible IDs with patch entries")
        return np.empty((0,CHANNELS),np.float32)
    inner = np.ones(len(patch)-1,bool); inner[offsets[1:-1]-1] = False
    require(np.all(np.diff(patch)[inner] > 0), "each point must have distinct sorted patch IDs")
    values = tokens[patch].astype(np.float64)
    result = (np.add.reduceat(values,offsets[:-1],axis=0)/count[:,None]).astype(np.float32)
    require(result.shape == (len(visible),CHANNELS) and np.isfinite(result).all(), "nonfinite pooled features")
    return result
