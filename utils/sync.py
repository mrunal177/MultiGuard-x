def compute_av_sync(video_path, max_frames=50):
    """
    Compatibility wrapper around the canonical audio-video sync scorer.
    """
    from context import compute_sync_score

    return compute_sync_score(video_path)
