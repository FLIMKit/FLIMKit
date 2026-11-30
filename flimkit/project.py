import json
import os
import shutil
from dataclasses import dataclass, asdict
from pathlib import Path

_SPTW_CANDIDATES = [
    '{stem}.sptw',
    'PTU.sptw',
    'FLIM.sptw',
]

PROJECT_FILENAME = 'project.json'
DEFAULT_OUTPUT_SUBDIR = 'output'

def _is_flim_file(p):
    if p.name == PROJECT_FILENAME:
        return False
    if not p.exists():
        return True
    from flimkit.formats import detect_format
    try:
        return detect_format(p) != 'unknown'
    except Exception:
        return False

@dataclass
class ScanRecord:
    stem: str
    scan_type: str
    source_path: str
    ptu_dir: str | None = None
    out_st: str | None = None
    output_prefix: str | None = None
    xlsx_path: str | None = None

    @property
    def roi_clean(self):
        return self.stem.replace(' ', '_')

    @property
    def session_path(self):
        if self.scan_type == 'fov':
            p = Path(self.source_path)
            candidate = p.parent / f'{p.stem}.roi_session.npz'
        elif self.scan_type == 'zstack':
            if not self.out_st:
                return None
            candidate = Path(self.out_st) / self.stem / f'{self.stem}_reference_fit.json'
        else:
            if not self.out_st:
                return None
            candidate = Path(self.out_st) / self.roi_clean / 'roi_session.npz'
        return candidate if candidate.exists() else None

    @property
    def phasor_session_path(self):
        if self.scan_type != 'fov':
            return None
        p = Path(self.source_path)
        candidate = p.parent / f'{p.stem}_phasor.npz'
        return candidate if candidate.exists() else None

    @property
    def has_session(self):
        return self.session_path is not None

    @property
    def has_phasor_session(self):
        return self.phasor_session_path is not None

class ProjectFile:

    def __init__(self, project_dir):
        self.project_dir = Path(project_dir).resolve()
        self.output_base = self.project_dir / DEFAULT_OUTPUT_SUBDIR
        self.scans = {}
        self.config = {}

    @classmethod
    def load_or_create(cls, project_dir):
        pf = cls(project_dir)
        json_path = pf.project_dir / PROJECT_FILENAME
        if json_path.exists():
            try:
                with open(json_path, encoding='utf-8') as fh:
                    data = json.load(fh)
                ob = data.get('output_base')
                if ob:
                    pf.output_base = Path(ob)
                for stem, rec_dict in data.get('scans', {}).items():
                    rec = ScanRecord(**{k: v for k, v in rec_dict.items() if k in ScanRecord.__dataclass_fields__})
                    if rec.scan_type == 'fov' and not _is_flim_file(Path(rec.source_path)):
                        continue
                    pf.scans[stem] = rec
                pf.config = data.get('config', {})
            except Exception as exc:
                shutil.copy2(json_path, json_path.with_name(json_path.name + '.bak'))
                print(f'[Project] Warning: could not read {json_path.name} ({exc}); kept a copy as {json_path.name}.bak')
        pf._scan_folder()
        return pf

    def save(self):
        self.project_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            'output_base': str(self.output_base),
            'scans': {stem: asdict(rec) for stem, rec in self.scans.items()},
        }
        if self.config:
            payload['config'] = self.config
        target = self.project_dir / PROJECT_FILENAME
        tmp = target.with_name(target.name + '.tmp')
        with open(tmp, 'w', encoding='utf-8') as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
        os.replace(tmp, target)

    def _scan_folder(self):
        from flimkit.formats import supported_extensions
        zstack_groups = {}
        zstack_slice_paths = set()
        try:
            from flimkit.utils.batch_fit import group_zstack_files
            for (region, t, s), zslices in group_zstack_files(self.project_dir).items():
                if t == 0 and s == 0 and len(zslices) >= 2:
                    zstack_groups[region] = zslices
                    zstack_slice_paths.update(str(p) for p in zslices.values())
        except Exception:
            pass
        _globs = tuple('*' + e for e in supported_extensions())
        flim_files = sorted(p for ext in _globs
                            for p in self.project_dir.glob(ext))
        for ptu in flim_files:
            if ptu.name.startswith('._'):
                continue
            if not _is_flim_file(ptu):
                continue
            if str(ptu) in zstack_slice_paths:
                continue
            if ptu.stem not in self.scans:
                xlsx_file = self.project_dir / f'{ptu.stem}.xlsx'
                xlsx_path = str(xlsx_file) if xlsx_file.exists() and not xlsx_file.name.startswith('._') else None
                self.scans[ptu.stem] = ScanRecord(
                    stem=ptu.stem,
                    scan_type='fov',
                    source_path=str(ptu),
                    ptu_dir=None,
                    out_st=None,
                    output_prefix=None,
                    xlsx_path=xlsx_path,
                )
        for region in zstack_groups:
            if region not in self.scans:
                self.scans[region] = ScanRecord(
                    stem=region,
                    scan_type='zstack',
                    source_path=str(self.project_dir),
                    ptu_dir=str(self.project_dir),
                    out_st=str(self.output_base),
                    output_prefix=None,
                    xlsx_path=None,
                )
        for xlif in sorted(self.project_dir.glob('*.xlif')):
            if xlif.name.startswith('._'):
                continue
            if xlif.stem not in self.scans:
                ptu_dir = self._find_sptw(xlif)
                self.scans[xlif.stem] = ScanRecord(
                    stem=xlif.stem,
                    scan_type='xlif',
                    source_path=str(xlif),
                    ptu_dir=str(ptu_dir) if ptu_dir else None,
                    out_st=str(self.output_base),
                    output_prefix=None,
                    xlsx_path=None,
                )

    def _find_sptw(self, xlif):
        base = xlif.parent
        for template in _SPTW_CANDIDATES:
            candidate = base / template.format(stem=xlif.stem)
            if candidate.is_dir():
                return candidate
        return None

    def update_after_fit(
        self,
        stem,
        *,
        out_st=None,
        output_prefix=None,
        ptu_dir=None,
    ):
        rec = self.scans.get(stem)
        if rec is None:
            return
        if out_st is not None:
            rec.out_st = out_st
        if output_prefix is not None:
            rec.output_prefix = output_prefix
        if ptu_dir is not None:
            rec.ptu_dir = ptu_dir

    def default_out_st(self, stem):
        rec = self.scans.get(stem)
        if rec and rec.out_st:
            return rec.out_st
        return str(self.output_base)

    def default_output_prefix(self, stem):
        rec = self.scans.get(stem)
        if rec and rec.output_prefix:
            return rec.output_prefix
        return stem

    def sorted_scans(self):
        yield from sorted(self.scans.items())
