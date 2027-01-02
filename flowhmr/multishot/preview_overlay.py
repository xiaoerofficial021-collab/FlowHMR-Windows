"""Read-only source-pixel evidence for the Web preview. Never run inference or repair caches."""
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from .alignment import SM
from .camera import project
from .fixed_camera_refinement import body_evidence
from .runtime import _observation_support, array_digest, file_revision_digest, load_paired_result
from .timeline import validity

_CACHE_ERRORS = (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError,
                 EOFError, OverflowError, BadZipFile)


def _read(path):
    return json.loads(path.read_text(encoding='utf8'))


def _lens(path, first, count):
    with np.load(path, allow_pickle=False) as data:
        a, b = data['frame_range']
        if not (a <= first and first + count <= b + 1 and str(data['k_space']) == 'original_frame'):
            raise ValueError('Incompatible source lens')
        return data['K'][first-a:first-a+count], data['image_size_hw']


def _measured_lens(root, mode, first, count, camera, identity):
    # The fitted camera can change focal length. Only accept a lens with the
    # exact fingerprint used to measure the cached 70-point observations.
    try:
        K, hw = _lens(root / f'input/input_{mode}_camera.npz', first, count)
        if array_digest(K) == identity['K']:
            return K, hw
    except _CACHE_ERRORS:
        pass
    if camera is None:
        raise ValueError('Missing measurement camera')
    if array_digest(camera.K) == identity['K']:
        return camera.K, camera.image_size_hw
    cuts = np.r_[0, np.flatnonzero(np.diff(camera.shot_ids)) + 1, count]
    prefix = 'raw_static' if mode == 'static' else 'raw'
    K = np.empty((count, 3, 3), dtype=np.float32)
    for a, b in zip(cuts, cuts[1:]):
        path = root / f'camera/{prefix}_{first+a}_{first+b-1}.npz'
        lens, hw = _lens(path, first+a, b-a)
        if lens.shape != (b-a, 3, 3) or not np.array_equal(hw, camera.image_size_hw):
            raise ValueError('Incompatible shot lens')
        K[a:b] = lens
    if array_digest(K) != identity['K']:
        raise ValueError('Unmatched shot lenses')
    return K, camera.image_size_hw


def _measurements(root, job, first, boxes, valid, eligible, camera, source):
    count = len(valid)
    video = root / 'input/input_30fps.mp4'
    if not video.is_file():
        return None
    linked = root / 'input/linked/camera_inputs.npz'
    archive = root / 'camera/inputs.npz'
    raw_camera = source.get('raw_camera')
    if linked.exists() or archive.exists():
        path = linked if linked.exists() else archive
        expected_source = 'linked_shot_cache' if path == linked else 'archived_inputs'
        if raw_camera and raw_camera != expected_source:
            return None
        proof = _read(path.with_suffix('.json'))
        if ((path == linked and 'video_sha256' not in proof)
                or proof['sha256'] != file_revision_digest(path)
                or proof['motion_sha256'] != file_revision_digest(root / 'motion.npz')
                or ('video_sha256' in proof and proof['video_sha256'] != file_revision_digest(video))
                or source.get('archive_sha256', proof['sha256']) != proof['sha256']):
            return None
        with np.load(path, allow_pickle=False) as data:
            if (int(data['track_start'] if path == linked else data.get('track_start', first)) != first
                    or not np.array_equal(data['valid'], valid)):
                return None
            support, _ = _observation_support(job, first, count, data.get('observed_frames'))
            if support is not None:
                eligible &= support
            return data['points'], data['K'], data['image_size_hw']

    if raw_camera in ('linked_shot_cache', 'archived_inputs'):
        return None
    mode = 'static' if job['params'].get('static_camera') else 'vggt'
    identity = source.get('observations_identity')
    saved = root / 'camera/observations.npz'
    if saved.is_file():
        proof = _read(saved.with_suffix('.json'))
        if not proof['identity'] or proof['sha256'] != file_revision_digest(saved):
            return None
        identity = identity or proof['identity']
    if identity:
        expected = dict(first=first, video_sha256=file_revision_digest(video), boxes=array_digest(boxes),
                        valid=array_digest(valid), K=identity['K'], method='upstream_scene_keypoints_body_70_v1')
        legacy = expected.copy()
        if not np.array_equal(eligible, valid):
            expected['observation_support'] = array_digest(eligible)
        if identity not in (legacy, expected):
            return None
        if saved.is_file():
            if proof['identity'] not in (legacy, expected):
                return None
            K, hw = _measured_lens(root, mode, first, count, camera, identity)
            with np.load(saved, allow_pickle=False) as data:
                return data['points'], K, hw

    # Direct generation sidecars predate the camera report. Check every
    # source frame, box and intrinsic against this job's own input cache.
    suffix = '_static' if mode == 'static' else ''
    path = root / f'input/input_sam3d_feat{suffix}.pt.observations.npz'
    if not path.is_file():
        return None
    K, hw = _lens(root / f'input/input_{mode}_camera.npz', first, count)
    with np.load(path, allow_pickle=False) as data:
        if (not np.array_equal(data['source_frames'], np.arange(first, first+count))
                or not np.array_equal(data['boxes'], boxes) or not np.array_equal(data['K'], K)
                or (identity and array_digest(K) != identity['K'])):
            return None
        return data['points'], K, hw


def _projected(root, camera, report, visible):
    # PreviewInspection.load may regenerate files. Only read its published
    # joint stream here, in the same world as the exported motion.
    info = _read(root / 'mesh/inspection.json')
    count = len(visible)
    if (info['version'] != 2 or info['identity']['motion_sha256'] != file_revision_digest(root / 'motion.npz')
            or info['frames'] != count or info.get('body_reference', 'neutral') != report.get('body_reference', 'neutral')):
        return None
    vertices = root / 'mesh/vertices.bin'
    if vertices.is_file():
        stat = vertices.stat()
        if info['identity']['vertices'] != [stat.st_size, stat.st_mtime_ns, stat.st_ino]:
            return None
    joints = np.fromfile(root / 'mesh/joints.bin', dtype='<f4').reshape(count, 52, 3)
    xy, depth = project(camera.RT, camera.K, joints[:, SM])
    return _pixels(xy, visible & camera.camera_valid[:, None] & (depth > .05))


def _pixels(xy, mask):
    mask = mask & np.isfinite(xy).all(axis=2)
    if not mask.any():
        return None
    rows = xy.astype(float).round(2).tolist()
    for i, j in zip(*np.nonzero(~mask)):
        rows[i][j] = None
    return rows


def _overlay(root, job):
    with np.load(root / 'input/input_bbox.npz', allow_pickle=False) as data:
        first, last = map(int, data['start_end'])
        count = last - first + 1
        boxes = data['bbox']
        support, _ = _observation_support(job, first, count, data.get('observed_frames'))
    if (first < 0 or count < 1 or boxes.shape != (count, 4)
            or (job.get('source_frames') and last >= job['source_frames'])
            or (job.get('track_range') and list(job['track_range']) != [first, last])):
        return None
    with np.load(root / 'motion.npz', allow_pickle=False) as data:
        if len(data['trans']) != count or int(data.get('mocap_framerate', 30)) != 30:
            return None
        valid = validity(data.get('valid_frames'), count)
    eligible = valid.copy() if support is None else valid & support
    camera, report = None, {}
    if not job.get('person_batch') and (root / 'camera/camera.npz').is_file():
        camera, report = load_paired_result(root)
        if camera.track_start != first or len(camera.RT) != count:
            return None
    source = report.get('source', {})
    measurement = _measurements(root, job, first, boxes, valid, eligible, camera, source)
    if measurement is None:
        return None
    points, K, hw = measurement
    if (points.shape != (count, 70, 3) or points.dtype.kind != 'f' or K.shape != (count, 3, 3)
            or hw.shape != (2,) or hw.dtype.kind not in 'iu' or not np.all(hw > 0)
            or (job.get('video_size') and not np.array_equal(job['video_size'], hw[::-1]))
            or not np.isfinite(K).all()
            or np.any(K[:, (0, 1), (0, 1)] <= 0) or not np.allclose(K[:, 2], [0, 0, 1])
            or (camera is not None and not np.array_equal(hw, camera.image_size_hw))):
        return None
    for ranges in ((source.get('observation_support') or {}).get('ranges'),
                   (job.get('fragment_stitching') or {}).get('visible_ranges')):
        if ranges is not None:
            allowed = np.zeros(count, bool)
            for a, b in ranges:
                allowed[max(a-first, 0):max(b-first, 0)] = True
            eligible &= allowed
    for a, b in (job.get('shot_linking_report') or {}).get('unobserved_source_ranges', []):
        eligible[max(a-first, 0):max(b-first, 0)] = False
    with np.errstate(invalid='ignore', over='ignore'):
        xy, visible, _ = body_evidence(points, K, eligible, hw)
    observed = _pixels(xy, visible)
    details = None
    try:
        from .preview_keypoints import landmarks
        details = landmarks(root, first, points, K, hw, eligible)
    except _CACHE_ERRORS:
        pass  # optional detail must never remove a usable body overlay
    if observed is None:
        if not details or not any(any(rows) for rows in details.values()):
            return None
        observed = [[None]*len(SM) for _ in range(count)]
    projected = None
    if camera is not None:
        try:
            projected = _projected(root, camera, report, visible)
        except _CACHE_ERRORS:
            pass
    return dict(start=first, end=last, fps=30, image_size_hw=hw.tolist(), observed=observed, projected=projected, details=details)


def preview_overlay(directory, job):
    """Missing or incompatible optional evidence leaves normal video playback intact."""
    if job.get('status') != 'done':
        return None
    try:
        return _overlay(Path(directory), job)
    except _CACHE_ERRORS:
        return None
