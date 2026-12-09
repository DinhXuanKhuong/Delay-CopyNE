"""Schedule audio arrivals in samples and expose only complete Kaldi frames."""


def arrivals(num_samples, sample_rate, frame_length, frame_shift, chunk_ms):
    """Yield (received_samples, complete_frames), including the last partial chunk."""
    period = num_samples if chunk_ms is None else sample_rate * chunk_ms // 1000
    if period < 1 or num_samples < 1:
        raise ValueError('Expected a positive audio length and chunk duration')
    for received in range(period, num_samples, period):
        yield received, frames_at(received, frame_length, frame_shift)
    yield num_samples, frames_at(num_samples, frame_length, frame_shift)


def frames_at(samples, frame_length, frame_shift):
    # Kaldi fbank uses snip_edges=True, so windows never read beyond received audio.
    return max(0, 1 + (samples - frame_length) // frame_shift)
