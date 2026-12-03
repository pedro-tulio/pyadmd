"""Trajectory-format helpers: DCD/XTC selection, frame counting and the OpenMM XTC reporter.

Leaf module: imports nothing from ``pyadmd`` at module level, so it can be
used by ``pyadmd.io.dcd`` without creating a circular import.
"""

import glob
import os
import struct
from typing import List, Optional, Tuple

import numpy as np

TRAJ_FORMATS: Tuple[str, ...] = ('dcd', 'xtc')

# XTC coordinate precision: coordinates are multiplied by this value and
# stored as integers, i.e. 1000 -> 0.001 nm (0.01 Å) resolution.
XTC_PRECISION: float = 1000.0

_XTC_MAGIC: int = 1995
_XTC_SMALL_NATOMS: int = 9      # frames with <= 9 atoms are stored uncompressed


def traj_ext(fmt: str) -> str:
    """
    Return the file extension (without dot) for a trajectory format.

    Args:
        fmt (str): ``'dcd'`` or ``'xtc'`` (case-insensitive).

    Returns:
        str: Lowercase extension.

    Raises:
        ValueError: If ``fmt`` is not a supported format.
    """
    fmt = str(fmt).lower()
    if fmt not in TRAJ_FORMATS:
        raise ValueError(f"Unknown trajectory format '{fmt}'; expected one of {TRAJ_FORMATS}.")
    return fmt


def traj_format_of(path: str) -> str:
    """
    Return the MDAnalysis ``format=`` string for a trajectory path.

    Args:
        path (str): Trajectory file path.

    Returns:
        str: ``'XTC'`` or ``'DCD'``, from the file extension (DCD if unknown).
    """
    return 'XTC' if str(path).lower().endswith('.xtc') else 'DCD'


def resolve_traj_file(directory: str, stem: str, preferred: str = 'dcd') -> Optional[str]:
    """
    Locate ``{directory}/{stem}.{ext}`` regardless of trajectory format.

    The preferred format is tried first; the other formats are a fallback so
    that legacy (DCD) directories remain readable.

    Args:
        directory (str): Directory to look in.
        stem (str): File name without extension (e.g. ``'rep1'``).
        preferred (str): Format tried first. Default: ``'dcd'``.

    Returns:
        str or None: Path of the first existing file, or None.
    """
    preferred = traj_ext(preferred)
    order = [preferred] + [f for f in TRAJ_FORMATS if f != preferred]
    for ext in order:
        path = os.path.join(directory, f"{stem}.{ext}")
        if os.path.exists(path):
            return path
    return None


def find_traj_files(directory: str, stem_pattern: str) -> List[str]:
    """
    Glob ``{directory}/{stem_pattern}.{dcd,xtc}`` and return all matches.

    Args:
        directory (str): Directory to look in.
        stem_pattern (str): Glob pattern for the file stem (e.g. ``'rep*'``).

    Returns:
        list[str]: Matching paths (all formats), unsorted.
    """
    files: List[str] = []
    for ext in TRAJ_FORMATS:
        files.extend(glob.glob(os.path.join(directory, f"{stem_pattern}.{ext}")))
    return files


def _scan_xtc(path: str) -> Tuple[int, int]:
    """
    Walk the XDR frame headers of an XTC file without decompressing.

    Frame layout (big-endian): magic, natoms, step, time, 9-float box, natoms;
    then, for natoms <= 9, 3*natoms floats; otherwise precision, minint[3],
    maxint[3], smallidx, byte count and the (4-byte padded) compressed data.

    Args:
        path (str): XTC file path.

    Returns:
        tuple[int, int]: ``(n_complete_frames, end_offset)``, where
            ``end_offset`` is the byte offset just after the last complete
            frame. Scanning stops at the first partial or unrecognized frame.
    """
    size = os.path.getsize(path)
    n_frames, offset = 0, 0
    with open(path, 'rb') as fh:
        while offset + 56 <= size:
            fh.seek(offset)
            head = fh.read(8)
            if len(head) < 8:
                break
            magic, natoms = struct.unpack('>ii', head)
            if magic != _XTC_MAGIC or natoms <= 0:
                break
            if natoms <= _XTC_SMALL_NATOMS:
                frame_size = 56 + 12 * natoms
            else:
                if offset + 92 > size:
                    break
                fh.seek(offset + 88)
                nbytes = struct.unpack('>i', fh.read(4))[0]
                if nbytes < 0:
                    break
                frame_size = 92 + ((nbytes + 3) & ~3)
            if offset + frame_size > size:
                break
            n_frames += 1
            offset += frame_size
    return n_frames, offset


def _count_xtc_frames(path: str) -> int:
    """
    Return the number of complete frames in an XTC file.

    Args:
        path (str): XTC file path.

    Returns:
        int: Complete frame count, or 0 on any error.
    """
    try:
        return _scan_xtc(path)[0]
    except Exception:
        return 0


def truncate_partial_xtc(path: str) -> int:
    """
    Remove a partial trailing frame (e.g. left by a crash) from an XTC file.

    Args:
        path (str): XTC file path. No-op if it does not exist.

    Returns:
        int: Number of complete frames remaining.
    """
    if not os.path.exists(path):
        return 0
    n_frames, end = _scan_xtc(path)
    if os.path.getsize(path) > end:
        with open(path, 'r+b') as fh:
            fh.truncate(end)
    return n_frames


def count_frames(path: str) -> int:
    """
    Return the number of frames in a DCD or XTC trajectory, dispatching on
    the file extension.

    Args:
        path (str): Trajectory file path.

    Returns:
        int: Frame count, or 0 on any error.
    """
    if str(path).lower().endswith('.xtc'):
        return _count_xtc_frames(path)
    from pyadmd.io.dcd import _count_dcd_frames   # lazy: avoids circular import
    return _count_dcd_frames(path)


class XTCReporter:
    """
    OpenMM reporter writing one XTC frame (full system, positions and box)
    every ``reportInterval`` steps, mirroring ``app.DCDReporter(...,
    enforcePeriodicBox=False)``.

    The MDAnalysis XDR writer can neither append nor flush frame by frame.
    Each frame is therefore compressed into a small temporary XTC file whose
    bytes are appended to the target file and flushed immediately. XTC frames
    are self-contained, so the concatenation is a valid trajectory, the file
    is consistent after every report, and ``append=True`` resumes an existing
    file (a partial trailing frame, e.g. from a crash, is truncated first).

    Coordinates are stored with precision ``XTC_PRECISION`` (0.001 nm). The
    frame ``step`` is the simulation's current step and ``time`` its time in
    ps, so both stay continuous across checkpoint restarts.
    """

    def __init__(self, file: str, reportInterval: int, append: bool = False,
                 enforcePeriodicBox: bool = False) -> None:
        """
        Args:
            file (str): Output XTC path.
            reportInterval (int): Steps between frames.
            append (bool): Resume an existing file instead of overwriting it.
            enforcePeriodicBox (bool): Wrap positions into the periodic box
                before writing. Default: False (matches the DCD behaviour).
        """
        self._file = file
        self._interval = reportInterval
        self._enforce = enforcePeriodicBox
        self._tmp = f"{file}.frame.tmp"
        self._n_atoms: Optional[int] = None
        if append and os.path.exists(file):
            truncate_partial_xtc(file)
            self._out = open(file, 'ab')
        else:
            self._out = open(file, 'wb')

    def describeNextReport(self, simulation):
        """Return the OpenMM report descriptor (positions only)."""
        steps = self._interval - simulation.currentStep % self._interval
        return (steps, True, False, False, False, self._enforce)

    def report(self, simulation, state) -> None:
        """
        Write one frame.

        Args:
            simulation (openmm.app.Simulation): The running simulation.
            state (openmm.State): State holding positions and box vectors.
        """
        from openmm import unit
        from MDAnalysis.lib.formats.libmdaxdr import XTCFile

        pos = np.ascontiguousarray(
            state.getPositions(asNumpy=True).value_in_unit(unit.nanometer),
            dtype=np.float32)
        box = np.ascontiguousarray(
            state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer),
            dtype=np.float32)
        step = int(simulation.currentStep)
        time = float(state.getTime().value_in_unit(unit.picosecond))
        if self._n_atoms is None:
            self._n_atoms = pos.shape[0]
        elif pos.shape[0] != self._n_atoms:
            raise ValueError("XTCReporter: atom count changed between frames.")

        xtc = XTCFile(self._tmp, 'w')
        try:
            xtc.write(pos, box, step, time, XTC_PRECISION)
        finally:
            xtc.close()
        with open(self._tmp, 'rb') as fh:
            self._out.write(fh.read())
        self._out.flush()

    def close(self) -> None:
        """Close the output file and remove the temporary frame file."""
        if not self._out.closed:
            self._out.close()
        if os.path.exists(self._tmp):
            os.remove(self._tmp)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def make_traj_reporter(fmt: str, path: str, interval: int, append: bool = False):
    """
    Build the OpenMM trajectory reporter for the requested format.

    Args:
        fmt (str): ``'dcd'`` or ``'xtc'``.
        path (str): Output file path.
        interval (int): Steps between frames.
        append (bool): Append to an existing file (restart/extension).

    Returns:
        openmm.app.DCDReporter or XTCReporter: Reporter writing the full
            system with ``enforcePeriodicBox=False``.

    Raises:
        ValueError: If ``fmt`` is not supported.
    """
    fmt = traj_ext(fmt)
    if fmt == 'xtc':
        return XTCReporter(path, interval, append=append, enforcePeriodicBox=False)
    from openmm import app
    return app.DCDReporter(path, interval, append=append, enforcePeriodicBox=False)
