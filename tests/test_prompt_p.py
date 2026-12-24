import numpy as np
import pytest

from run_prompt_p import channel_frames, onset, permute, validate_clock


def test_temporal_frames_never_cross_registered_cutoffs():
    rows = [
        dict(side=side, width_seconds=width, last_input_relative_s=last, violations=0)
        for side, widths, last in (("anchor",[0],-61),("normal",[15,30],-1),("fault",[15,30],59))
        for width in widths
    ]
    validate_clock(rows)
    for i, past in enumerate((-60,0,0,60,60)):
        changed = rows.copy()
        changed[i] = {**rows[i], "last_input_relative_s":past}
        with pytest.raises(ValueError, match="outside"):
            validate_clock(changed)
    with pytest.raises(ValueError, match="Expected four"):
        channel_frames(np.zeros((1,5,7)))


def test_temporal_onset_and_shuffle_preserve_missingness():
    values=np.zeros((2,4,7))
    values[0,0,0]=3
    values[0,1,0]=4
    values[1,0,1]=np.nan
    frames=channel_frames(values)
    assert np.array_equal(onset(frames)[:,0],[.25,1.])
    shuffled=permute(frames,"demo",1305)
    assert np.array_equal(shuffled,permute(frames,"demo",1305))
    assert np.array_equal(np.sort(shuffled,axis=1),np.sort(frames,axis=1))
