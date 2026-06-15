"""Load TESS light curves from FITS files or the MAST archive via lightkurve."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from ._logging import get_logger

log = get_logger(__name__)


@dataclass
class LightCurve:
    """A normalized TESS light curve ready for detrending.

    Attributes
    ----------
    time : np.ndarray
        Time in BTJD (Barycentric TESS Julian Date) days.
    flux : np.ndarray
        Normalized flux (median ~ 1.0).
    flux_err : np.ndarray
        Per-point 1-sigma flux uncertainty.
    quality : np.ndarray
        Bitmask of TESS quality flags (0 = good).
    tic_id : int
        TESS Input Catalog identifier.
    sector : Optional[int]
        TESS observing sector.
    cadence_s : Optional[float]
        Effective exposure time per sample in seconds.
    """

    time: np.ndarray
    flux: np.ndarray
    flux_err: np.ndarray
    quality: np.ndarray
    tic_id: int = 0
    sector: Optional[int] = None
    cadence_s: Optional[float] = None

    @property
    def n_points(self) -> int:
        return int(self.time.size)

    @property
    def baseline_days(self) -> float:
        return float(self.time[-1] - self.time[0])

    def quality_mask(self) -> np.ndarray:
        """Boolean mask of inliers (quality == 0 and finite flux)."""
        finite = np.isfinite(self.time) & np.isfinite(self.flux) & np.isfinite(self.flux_err)
        good = (self.quality == 0) & finite & (self.flux_err > 0)
        return good

    def clean(self) -> "LightCurve":
        """Return a copy with non-finite / flagged points removed."""
        m = self.quality_mask()
        return LightCurve(
            time=self.time[m].astype(np.float64),
            flux=self.flux[m].astype(np.float64),
            flux_err=self.flux_err[m].astype(np.float64),
            quality=self.quality[m].astype(np.int32),
            tic_id=self.tic_id,
            sector=self.sector,
            cadence_s=self.cadence_s,
        )

    def __repr__(self) -> str:
        return (
            f"LightCurve(tic={self.tic_id}, sector={self.sector}, "
            f"n={self.n_points}, baseline={self.baseline_days:.1f}d)"
        )


def from_fits(path: str | Path) -> LightCurve:
    """Load a TESS FITS file using lightkurve.

    Falls back to astropy.io.fits if lightkurve is unavailable.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    try:
        import lightkurve as lk  # type: ignore

        lc = lk.read(path)
        return _from_lightkurve(lc)
    except ImportError:
        log.warning("lightkurve not installed; using astropy.io.fits fallback")
        return _from_astropy_fits(path)


def from_tic(tic_id: int, sector: Optional[int] = None, author: str = "spoc") -> LightCurve:
    """Download a TESS light curve for a given TIC ID using lightkurve.

    Parameters
    ----------
    tic_id : int
        TESS Input Catalog identifier (e.g. 307210830).
    sector : Optional[int]
        If given, restrict to that observing sector.
    author : str
        Pipeline author; "spoc" for 2-min and short-cadence, "qlp" for 30-min.
    """
    import lightkurve as lk  # type: ignore

    log.info("Downloading TIC %s (sector=%s, author=%s)", tic_id, sector, author)
    sr = lk.search_lightcurve(f"TIC {tic_id}", sector=sector, author=author)
    if len(sr) == 0:
        raise ValueError(f"No TESS light curve found for TIC {tic_id} (sector={sector})")
    lc = sr.download()
    if lc is None:
        raise RuntimeError(f"Failed to download light curve for TIC {tic_id}")
    return _from_lightkurve(lc, tic_id=tic_id)


def _from_lightkurve(lc, tic_id: int = 0) -> LightCurve:
    """Convert a lightkurve LightCurve object to our LightCurve dataclass."""
    try:
        time = lc.time.value
    except AttributeError:
        time = np.asarray(lc.time)
    flux = np.asarray(lc.flux)
    flux_err = np.asarray(lc.flux_err) if lc.flux_err is not None else np.full_like(flux, np.nan)
    quality = np.asarray(lc.quality) if hasattr(lc, "quality") and lc.quality is not None else np.zeros_like(flux, dtype=np.int32)
    sector = getattr(lc, "sector", None)
    return LightCurve(time=time, flux=flux, flux_err=flux_err, quality=quality, tic_id=tic_id, sector=sector)


def _from_astropy_fits(path: Path) -> LightCurve:
    """Minimal astropy fallback reader for TESS FITS files."""
    from astropy.io import fits  # type: ignore

    with fits.open(path, memmap=True) as hdul:
        # TESS SPOC light curves are in extension 1 (LIGHTCURVE)
        hdu = hdul[1]
        time = np.asarray(hdu.data["TIME"], dtype=np.float64)
        flux = np.asarray(hdu.data["PDCSAP_FLUX"], dtype=np.float64)
        if "PDCSAP_FLUX_ERR" in hdu.data.names:
            flux_err = np.asarray(hdu.data["PDCSAP_FLUX_ERR"], dtype=np.float64)
        else:
            flux_err = np.asarray(hdu.data["SAP_FLUX_ERR"], dtype=np.float64)
        quality = np.asarray(hdu.data["QUALITY"], dtype=np.int32)
        # Header keywords
        header = hdu.header
        tic_id = int(header.get("TICID", 0))
        sector = header.get("SECTOR")
    return LightCurve(time=time, flux=flux, flux_err=flux_err, quality=quality, tic_id=tic_id, sector=sector)
