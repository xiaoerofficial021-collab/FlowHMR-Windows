"""Paired camera bundles. The stored motion and camera are never modified."""
from dataclasses import replace
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from .camera import transform_parameters
from .quality import camera_coverage, camera_quality
from .runtime import load_paired_result
from .timeline import gap_report, source_body_visibility


def camera_bundle(directory, format_name, joints, transform=None, *, paired=None):
    if format_name not in ('vmd', 'fbx', 'npz'):
        raise ValueError('Camera export supports VMD, FlowHMR FBX or NPZ')
    root = Path(directory)
    original, recovery = paired or load_paired_result(root)
    role28=None
    if isinstance(transform,dict) and 'pmx_frame28' in transform:
        if (format_name!='vmd' or (root/'scene.json').exists() or joints is None or
            'frame_translations' not in transform or not isinstance(transform['pmx_frame28'],dict)):
            raise ValueError('角色构图仅支持单人 PMX 的 VMD 相机导出')
        transform=dict(transform)
        role28=transform.pop('pmx_frame28')
    fitted,fit31=original,None
    if isinstance(transform,dict) and 'pmx_frame31' in transform:
        if (format_name!='vmd' or role28 is not None or (root/'scene.json').exists() or
                joints is None or 'frame_translations' not in transform):
            raise ValueError('角色构图仅支持单人 PMX 的 VMD 相机导出')
        from .camera_refine31 import fit_for_job
        transform=dict(transform)
        fitted,fit31=fit_for_job(root,original,recovery,transform.pop('pmx_frame31'))
    scale, translation = transform_parameters(transform, original)
    camera = fitted.transformed(scale, translation)
    from .ground import stored_floor
    ground = stored_floor(root)
    if translation.ndim == 1:
        ground = ground * scale + float(translation[1])
    if joints is not None:
        joints = np.asarray(joints) * scale + (translation if translation.ndim == 1 else translation[:, None])
    with np.load(root / 'motion.npz', allow_pickle=False) as motion:
        if 'trans' in motion:
            if len(motion['trans']) != len(camera.RT):
                raise ValueError('Paired camera and motion lengths differ')
            # The existing single-person motion exporters start at frame zero.
            # Preview and raw observations still use the original video offset.
            camera = replace(camera, track_start=0)
            gaps = gap_report(motion, 0)
        else:
            from .timeline import intervals
            scene = json.loads((root / 'scene.json').read_text(encoding='utf8'))
            if scene['num_frames'] != len(camera.RT):
                raise ValueError('Shared camera and scene lengths differ')
            gaps = dict(fps=30, track_start=camera.track_start, interval_convention='half_open_source_frames',
                        people=scene['people'], gaps=[[a+camera.track_start, b+camera.track_start]
                        for a,b in intervals(~camera.camera_valid)])
    from . import shot_map28, camera_tracks28
    try:
        info28=shot_map28.cached(root,original.track_start,len(original.RT))
    except (ValueError,OSError):
        info28=None
    camera,plan28=camera_tracks28.prepare(camera,info28,original.track_start,reference=original,
        source31=root if 'camera_refinement31' in recovery else None)
    if not camera.camera_valid.any():
        raise ValueError('当前镜头没有可导出的相机观测，人物动作已保留')
    report = {'camera_transform': (dict(scale=scale, translation=translation.tolist()) if translation.ndim == 1
                                  else dict(scale=scale, method='head_to_sole_and_animated_pelvis',
                                            sampled_frames=len(transform['frame_translations']),
                                            source_start_frame=transform['start_frame'])),
              'motion': gaps, 'camera': {'format': format_name},
              'timeline': {'source_track_start': original.track_start,
                           'export_track_start': camera.track_start, 'fps': camera.fps},
              'source_world': 'paired_motion_y_up_metres',
              'required_aspect_ratio': float(camera.image_size_hw[1] / camera.image_size_hw[0])}
    report['quality'] = recovery.get('quality') or camera_quality(recovery)
    report['coverage'] = recovery.get('coverage') or camera_coverage(original)
    body_visible = source_body_visibility(original, recovery)
    if (root / 'scene.json').exists():
        report['character_scale_policy'] = 'Camera uses the first selected character scale; different body sizes cannot all preserve the same projection.'
    report['recovery'] = recovery
    body_visible = (np.asarray(body_visible,dtype=bool) & camera.camera_valid).tolist()
    report['export_valid_keys']=int(camera.camera_valid.sum())
    report['export_gaps']=plan28['gaps']
    report['view_count']=len(plan28['views'])
    report['shot_count']=len(plan28['shots'])
    if fit31 is not None:
        plan28['character_framing']=report['character_framing']=fit31
    if role28 is not None:
        paths=list((root/'input').glob('*.observations.npz'))
        if len(paths)!=1:
            raise ValueError('当前任务缺少唯一的关键点记录，请用普通 VMD 相机')
        with np.load(paths[0],allow_pickle=False) as observed:
            points28=observed['points']
            K28=observed['K']
        camera,fit28=camera_tracks28.frame_role(camera,joints,points28,K28,role28,body_visible)
        plan28['character_framing']=report['character_framing']=fit28
    folder = root / 'camera/exports'
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='paired-', dir=folder) as temp:
        temp = Path(temp)
        camera.save(temp / 'camera.npz')
        (temp / 'camera.json').write_text(json.dumps({**camera.json(ground),
            'source_track_start': original.track_start, 'quality': report['quality'],
            'source_body_visible': body_visible,
            'coverage': report['coverage']},
            ensure_ascii=False, allow_nan=False), encoding='utf-8')
        if format_name == 'vmd':
            from .camera_vmd import export_camera_vmd
            report['camera'] = export_camera_vmd(camera, joints, temp / 'camera.vmd', source_body_visible=body_visible)
        elif format_name == 'fbx':
            from .camera_fbx import export_camera_fbx
            report['camera'] = export_camera_fbx(camera, temp / 'camera.fbx')
        camera_tracks28.write_shot_files(temp,camera,plan28,format_name,joints,body_visible)
        (temp / 'export-report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        (temp / 'READ_ME.txt').write_text(
            'FlowHMR paired motion and camera\n'
            '相机独立轨道。先看全程相机，或按切换表启用单个机位，分镜保留时间偏移。\n'
            '切换表和轨迹表均从 0 开始，区间不含结束帧，source 指 30 帧时间轴，export 对应动作文件。\n'
            '坐标以动作世界为准，Y 向上，单位米。四元数 xyzw 表示 OpenCV 相机到世界。\n'
            '空白帧没有关键帧。机位编号根据镜头和背景估计，同机位复用是候选关系。\n'
            '无法还原未出现在画面中的机位，也无法保证真实尺度。\n'
            '30 FPS. Import the camera alongside the motion. The source start and export start are in export-report.json.\n'
            'VMD: load the character motion on the same PMX, and camera.vmd on the camera.\n'
            'Blender mmd_tools: import the PMX and both VMD files at scale 0.08, current frame 0, frame margin 0.\n'
            'Enable the model root Use Property Driver option for display and IK animation.\n'
            'VMD uses one integer vertical FOV per shot plus optical-axis dolly. FBX averages fx/fy.\n'
            'These are approximations. camera.npz and camera.json retain full intrinsics and independent camera validity.\n'
            'Camera gaps contain no keys. FBX holds the last camera until the next shot or valid key.\n'
            'camera.json includes source_body_visible for complete cutaways without body observations.\n'
            'VMD players may interpolate across gaps. Check the report for source visibility.\n'
            'A reference pose at FBX frame -1 is outside the paired camera timeline.\n'
            'The character model and textures are not included.\n', encoding='utf-8')
        if role28 is not None:
            camera_tracks28.write_fit_note(temp,plan28)
        elif fit31 is not None:
            note=temp/'READ_ME.txt'
            applied=sum(bool(row['applied']) for row in fit31['shots'])
            held=camera_tracks28.write_short_hold(temp,plan28)
            extra=(f'如转场发生滑动，可改用「短空档保持」版本，{held} 帧沿用前一帧机位。\n' if held else '')
            note.write_text(
                ('此相机与同次导出的 PMX 角色动作配套使用。请将相机和人物两份 VMD 分别导入。\n'
                 f'已按角色眼睛、肩和髋的位置校准 {applied} 段，未通过复核的区间保留原始构图。'
                 '每段只使用一个固定的校准值，原任务的相机和动作不变。\n'
                 '相机位置由视频估计，具体调整见 export-report.json 的 character_framing。\n'+extra+'\n')
                +note.read_text('utf8'), encoding='utf8')
        stream = BytesIO()
        with ZipFile(stream, 'w', ZIP_DEFLATED) as archive:
            for path in sorted(temp.iterdir()):
                archive.write(path, path.name)
        stream.seek(0)
        return stream
