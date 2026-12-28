//! Optional HDF5 runtime reader for Leike, Bayestar and DECaPS maps.
//! HDF5 performs datatype conversion and decompression. No HDF5 SDK is needed to build.
use libloading::Library;
use std::{
    ffi::{c_char, c_int, c_void, CString},
    path::Path,
};

type Id = i64;
type Size = u64;
type Close = unsafe extern "C" fn(Id) -> c_int;
type Open = unsafe extern "C" fn(Id, *const c_char, Id) -> Id;
type Read = unsafe extern "C" fn(Id, Id, Id, Id, Id, *mut c_void) -> c_int;

struct Api {
    _library: &'static Library,
    file_open: unsafe extern "C" fn(*const c_char, c_int, Id) -> Id,
    file_close: Close,
    dataset_open: Open,
    dataset_close: Close,
    dataset_space: unsafe extern "C" fn(Id) -> Id,
    space_close: Close,
    space_rank: unsafe extern "C" fn(Id) -> c_int,
    space_dims: unsafe extern "C" fn(Id, *mut Size, *mut Size) -> c_int,
    select: unsafe extern "C" fn(
        Id,
        c_int,
        *const Size,
        *const Size,
        *const Size,
        *const Size,
    ) -> c_int,
    space_create: unsafe extern "C" fn(c_int, *const Size, *const Size) -> Id,
    read: Read,
    native_double: Id,
    type_create: unsafe extern "C" fn(c_int, usize) -> Id,
    type_insert: unsafe extern "C" fn(Id, *const c_char, usize, Id) -> c_int,
    type_close: Close,
    attr_open: unsafe extern "C" fn(Id, *const c_char, *const c_char, Id, Id) -> Id,
    attr_space: unsafe extern "C" fn(Id) -> Id,
    attr_read: unsafe extern "C" fn(Id, Id, *mut c_void) -> c_int,
    attr_close: Close,
    silence: unsafe extern "C" fn(
        Id,
        Option<unsafe extern "C" fn(Id, *mut c_void) -> c_int>,
        *mut c_void,
    ) -> c_int,
}

impl Api {
    fn global() -> Result<&'static Self, String> {
        // HDF5 installs thread-local destructors. Keep its library loaded
        // until process exit.
        static API: std::sync::OnceLock<Result<Api, String>> = std::sync::OnceLock::new();
        API.get_or_init(Api::load).as_ref().map_err(Clone::clone)
    }

    fn load() -> Result<Self, String> {
        let mut last = String::new();
        for name in [
            "libhdf5.so",
            "libhdf5_serial.so",
            "libhdf5.so.310",
            "libhdf5_serial.so.310",
            "libhdf5_serial.so.103",
            "libhdf5.dylib",
            "hdf5.dll",
            "libhdf5-310.dll",
        ] {
            let lib = match unsafe { Library::new(name) } {
                Ok(lib) => lib,
                Err(e) => {
                    last = e.to_string();
                    continue;
                }
            };
            // Even a partially initialized HDF5 library may install TLS destructors.
            let lib = Box::leak(Box::new(lib));
            let result = unsafe { Self::from_library(lib) };
            match result {
                Ok(api) => return Ok(api),
                Err(e) => last = e,
            }
        }
        Err(format!("Brak biblioteki uruchomieniowej HDF5: {last}"))
    }

    unsafe fn from_library(lib: &'static Library) -> Result<Self, String> {
        unsafe fn symbol<T: Copy>(lib: &Library, name: &[u8]) -> Result<T, String> {
            lib.get::<T>(name).map(|s| *s).map_err(|e| e.to_string())
        }
        macro_rules! sym {
            ($name:literal) => {
                symbol(&lib, concat!($name, "\0").as_bytes())?
            };
        }
        let init: unsafe extern "C" fn() -> c_int = sym!("H5open");
        if init() < 0 {
            return Err("H5open nie powiodło się".into());
        }
        let silence: unsafe extern "C" fn(
            Id,
            Option<unsafe extern "C" fn(Id, *mut c_void) -> c_int>,
            *mut c_void,
        ) -> c_int = sym!("H5Eset_auto2");
        silence(0, None, std::ptr::null_mut());
        Ok(Self {
            file_open: sym!("H5Fopen"),
            file_close: sym!("H5Fclose"),
            dataset_open: sym!("H5Dopen2"),
            dataset_close: sym!("H5Dclose"),
            dataset_space: sym!("H5Dget_space"),
            space_close: sym!("H5Sclose"),
            space_rank: sym!("H5Sget_simple_extent_ndims"),
            space_dims: sym!("H5Sget_simple_extent_dims"),
            select: sym!("H5Sselect_hyperslab"),
            space_create: sym!("H5Screate_simple"),
            read: sym!("H5Dread"),
            native_double: *symbol::<*const Id>(&lib, b"H5T_NATIVE_DOUBLE_g\0")?,
            type_create: sym!("H5Tcreate"),
            type_insert: sym!("H5Tinsert"),
            type_close: sym!("H5Tclose"),
            attr_open: sym!("H5Aopen_by_name"),
            attr_space: sym!("H5Aget_space"),
            attr_read: sym!("H5Aread"),
            attr_close: sym!("H5Aclose"),
            silence,
            _library: lib,
        })
    }

    fn dimensions(&self, space: Id) -> Result<Vec<Size>, String> {
        let n = unsafe { (self.space_rank)(space) };
        if !(0..=8).contains(&n) {
            return Err("Nieprawidłowy wymiar HDF5.".into());
        }
        let mut dims = vec![0; n as usize];
        if n > 0 && unsafe { (self.space_dims)(space, dims.as_mut_ptr(), std::ptr::null_mut()) } < 0
        {
            return Err("Nie można odczytać wymiarów HDF5.".into());
        }
        Ok(dims)
    }

    fn dataset(&self, file: Id, name: &str) -> Result<Dataset<'_>, String> {
        let name_c = CString::new(name).map_err(|e| e.to_string())?;
        let id = unsafe { (self.dataset_open)(file, name_c.as_ptr(), 0) };
        if id < 0 {
            return Err(format!("Brak zbioru HDF5 {name}."));
        }
        let space = unsafe { (self.dataset_space)(id) };
        if space < 0 {
            unsafe {
                (self.dataset_close)(id);
            }
            return Err("Brak przestrzeni danych HDF5.".into());
        }
        let dims = self.dimensions(space)?;
        Ok(Dataset {
            api: self,
            id,
            space,
            dims,
        })
    }

    fn attribute(&self, file: Id, object: &str, name: &str) -> Result<Vec<f64>, String> {
        let object = CString::new(object).map_err(|e| e.to_string())?;
        let name_c = CString::new(name).map_err(|e| e.to_string())?;
        let attr = unsafe { (self.attr_open)(file, object.as_ptr(), name_c.as_ptr(), 0, 0) };
        if attr < 0 {
            return Err(format!("Brak atrybutu {name}."));
        }
        let space = unsafe { (self.attr_space)(attr) };
        let result = (|| {
            if space < 0 {
                return Err("Brak przestrzeni atrybutu.".into());
            }
            let dims = self.dimensions(space)?;
            let n = dims
                .iter()
                .try_fold(1usize, |a, b| a.checked_mul(*b as usize))
                .ok_or("Zbyt duży atrybut")?;
            if n > 1_000_000 {
                return Err("Zbyt duży atrybut HDF5.".into());
            }
            let mut out = vec![0.0; n];
            if unsafe { (self.attr_read)(attr, self.native_double, out.as_mut_ptr().cast()) } < 0 {
                return Err("Błąd odczytu atrybutu HDF5.".into());
            }
            Ok(out)
        })();
        unsafe {
            if space >= 0 {
                (self.space_close)(space);
            }
            (self.attr_close)(attr);
        }
        result
    }
}

struct Dataset<'a> {
    api: &'a Api,
    id: Id,
    space: Id,
    dims: Vec<Size>,
}
impl Drop for Dataset<'_> {
    fn drop(&mut self) {
        unsafe {
            (self.api.space_close)(self.space);
            (self.api.dataset_close)(self.id);
        }
    }
}
impl Dataset<'_> {
    fn slice(&self, start: &[Size], count: &[Size]) -> Result<Vec<f64>, String> {
        if start.len() != self.dims.len()
            || count.len() != self.dims.len()
            || start
                .iter()
                .zip(count)
                .zip(&self.dims)
                .any(|((&s, &c), &d)| s > d || c > d - s)
        {
            return Err("Indeks poza zakresem HDF5.".into());
        }
        let n = count
            .iter()
            .try_fold(1usize, |a, b| a.checked_mul(*b as usize))
            .ok_or("Zbyt duży odczyt HDF5")?;
        if n > 50_000_000 {
            return Err("Zbyt duży odczyt HDF5.".into());
        }
        let mut out = vec![0.0; n];
        unsafe {
            if (self.api.select)(
                self.space,
                0,
                start.as_ptr(),
                std::ptr::null(),
                count.as_ptr(),
                std::ptr::null(),
            ) < 0
            {
                return Err("Nie można wybrać danych HDF5.".into());
            }
            let mem =
                (self.api.space_create)(count.len() as c_int, count.as_ptr(), std::ptr::null());
            if mem < 0 {
                return Err("Nie można utworzyć przestrzeni HDF5.".into());
            }
            let status = (self.api.read)(
                self.id,
                self.api.native_double,
                mem,
                self.space,
                0,
                out.as_mut_ptr().cast(),
            );
            (self.api.space_close)(mem);
            if status < 0 {
                return Err("Błąd odczytu danych HDF5.".into());
            }
        }
        Ok(out)
    }
    fn field(&self, name: &str) -> Result<Vec<f64>, String> {
        if self.dims.len() != 1 || self.dims[0] > 50_000_000 {
            return Err("Nieprawidłowa tabela HDF5.".into());
        }
        let name = CString::new(name).map_err(|e| e.to_string())?;
        unsafe {
            // H5T_COMPOUND = 6. HDF5 converts a named member into a native double.
            let ty = (self.api.type_create)(6, 8);
            if ty < 0 {
                return Err("Nie można utworzyć typu HDF5.".into());
            }
            if (self.api.type_insert)(ty, name.as_ptr(), 0, self.api.native_double) < 0 {
                (self.api.type_close)(ty);
                return Err("Nie można odczytać pola HDF5.".into());
            }
            let n = self.dims[0] as usize;
            let mut out = vec![0.0; n];
            let status = (self.api.read)(self.id, ty, 0, 0, 0, out.as_mut_ptr().cast());
            (self.api.type_close)(ty);
            if status < 0 {
                return Err(format!(
                    "Brak pola {} w tabeli HDF5.",
                    name.to_string_lossy()
                ));
            }
            Ok(out)
        }
    }
}

struct H5 {
    api: &'static Api,
    file: Id,
    _lock: std::sync::MutexGuard<'static, ()>,
}
impl Drop for H5 {
    fn drop(&mut self) {
        unsafe {
            (self.api.file_close)(self.file);
        }
    }
}
impl H5 {
    fn open(path: &Path) -> Result<Self, String> {
        static HDF_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let lock = HDF_LOCK
            .lock()
            .map_err(|_| "Blokada HDF5 jest niedostępna.")?;
        let api = Api::global()?;
        unsafe {
            (api.silence)(0, None, std::ptr::null_mut());
        }
        let name = CString::new(path.to_string_lossy().as_bytes()).map_err(|e| e.to_string())?;
        let file = unsafe { (api.file_open)(name.as_ptr(), 0, 0) };
        if file < 0 {
            return Err("Nie można otworzyć mapy HDF5.".into());
        }
        Ok(Self {
            api,
            file,
            _lock: lock,
        })
    }
}

use crate::dust_map::{healpix_nested, sample_grid, DustVolume, Source};
use crate::plate_solver::AstrometricSolution;
use std::collections::HashMap;

fn dm_to_pc(dm: f64) -> f64 {
    10.0_f64.powf((dm + 5.0) / 5.0)
}
fn pc_to_dm(pc: f64) -> f64 {
    5.0 * pc.log10() - 5.0
}

fn cumulative(edges: &[f64], row: &[f64], distance: f64) -> Option<f64> {
    if !distance.is_finite() || distance <= 0.0 || edges.len() != row.len() || edges.is_empty() {
        return None;
    }
    let dm = pc_to_dm(distance);
    if dm < edges[0] || dm > *edges.last()? {
        return None;
    }
    let hi = edges.partition_point(|x| *x < dm).min(edges.len() - 1);
    let lo = hi.saturating_sub(1);
    let f = if hi == lo {
        0.0
    } else {
        (dm - edges[lo]) / (edges[hi] - edges[lo])
    };
    let v = row[lo] + (row[hi] - row[lo]) * f;
    v.is_finite().then_some(v)
}

fn density(edges: &[f64], row: &[f64], reliable: (f64, f64), d: f64, step: f64) -> Option<f32> {
    let a = (d - step * 0.5)
        .max(dm_to_pc(edges[0]))
        .max(dm_to_pc(reliable.0));
    let b = (d + step * 0.5)
        .min(dm_to_pc(*edges.last()?))
        .min(dm_to_pc(reliable.1));
    if b <= a || d < a || d > b || !reliable.0.is_finite() || !reliable.1.is_finite() {
        return None;
    }
    let v = (cumulative(edges, row, b)? - cumulative(edges, row, a)?) / (b - a);
    v.is_finite().then_some(v.max(0.0) as f32)
}

fn scalar(ds: &Dataset<'_>, index: u64) -> Result<f64, String> {
    ds.slice(&[index], &[1])?
        .first()
        .copied()
        .ok_or_else(|| "Pusty odczyt HDF5.".into())
}

pub fn sample(
    source: Source,
    solution: &AstrometricSolution,
    distance: f64,
    height: f64,
) -> Result<DustVolume, String> {
    sample_file(source, &source.path(), solution, distance, height)
}

fn sample_file(
    source: Source,
    path: &Path,
    solution: &AstrometricSolution,
    distance: f64,
    height: f64,
) -> Result<DustVolume, String> {
    let h5 = H5::open(path)?;
    if source == Source::Leike {
        let mean = h5.api.dataset(h5.file, "/mean")?;
        if mean.dims != [740, 740, 540] {
            return Err("Nieprawidłowa siatka mapy Leike.".into());
        }
        let mut cache = HashMap::<[u64; 3], f32>::new();
        return sample_grid(solution, distance, height, (0.0, 590.0), |l, b, d, _| {
            let xyz = [d * b.cos() * l.cos(), d * b.cos() * l.sin(), d * b.sin()];
            let origin = [-370.0, -370.0, -270.0];
            let mut idx = [0u64; 3];
            for i in 0..3 {
                let x = (xyz[i] - origin[i]).floor();
                if x < 0.0 || x >= mean.dims[i] as f64 {
                    return Ok(None);
                }
                idx[i] = x as u64;
            }
            if let Some(v) = cache.get(&idx) {
                return Ok(v.is_finite().then_some(*v));
            }
            let v = mean.slice(&idx, &[1, 1, 1])?[0] as f32;
            cache.insert(idx, v);
            Ok((v.is_finite() && v >= 0.0).then_some(v))
        });
    }
    let edges = h5.api.attribute(h5.file, "/pixel_info", "DM_bin_edges")?;
    if edges.len() < 2
        || edges.iter().any(|v| !v.is_finite())
        || edges.windows(2).any(|p| p[0] >= p[1])
    {
        return Err("Nieprawidłowe moduły odległości HDF5.".into());
    }
    let bounds = (dm_to_pc(edges[0]), dm_to_pc(*edges.last().unwrap()));
    let data = h5.api.dataset(
        h5.file,
        if source == Source::Bayestar {
            "/best_fit"
        } else {
            "/mean"
        },
    )?;
    let n = if source == Source::Bayestar {
        if data.dims.len() != 2 || data.dims[1] != edges.len() as u64 {
            return Err("Nieprawidłowa mapa Bayestar.".into());
        }
        data.dims[0]
    } else {
        if data.dims.len() != 3 || data.dims[1] != 1 || data.dims[2] != edges.len() as u64 {
            return Err("Nieprawidłowa mapa DECaPS.".into());
        }
        data.dims[0]
    };
    let mut levels = Vec::new();
    let mut bayestar = None;
    let mut decaps = None;
    if source == Source::Bayestar {
        let info = h5.api.dataset(h5.file, "/pixel_info")?;
        let ns = info.field("nside")?;
        let hp = info.field("healpix_index")?;
        let min = info.field("DM_reliable_min")?;
        let max = info.field("DM_reliable_max")?;
        let converged = info.field("converged")?;
        if ns.len() != n as usize || hp.len() != ns.len() {
            return Err("Nieprawidłowe piksele Bayestar.".into());
        }
        let mut start = 0;
        while start < ns.len() {
            let end = ns.partition_point(|v| *v <= ns[start]);
            let level = ns[start] as u32;
            if !level.is_power_of_two() || end <= start {
                return Err("Nieprawidłowa siatka HEALPix.".into());
            }
            levels.push((level, start, end));
            start = end;
        }
        bayestar = Some((hp, min, max, converged));
    } else {
        let ns = h5.api.attribute(h5.file, "/pixel_info", "nside")?;
        let level = ns.first().copied().unwrap_or(0.0) as u32;
        if !level.is_power_of_two() {
            return Err("Nieprawidłowy NSIDE DECaPS.".into());
        }
        levels.push((level, 0, n as usize));
        decaps = Some((
            h5.api.dataset(h5.file, "/pixel_info/healpix_index")?,
            h5.api.dataset(h5.file, "/pixel_info/DM_reliable_min")?,
            h5.api.dataset(h5.file, "/pixel_info/DM_reliable_max")?,
            h5.api.dataset(h5.file, "/pixel_info/converged")?,
        ));
    }
    let highest_nside = levels.last().ok_or("Brak poziomów HEALPix.")?.0;
    let mut rows = HashMap::<u64, Option<(Vec<f64>, (f64, f64))>>::new();
    sample_grid(solution, distance, height, bounds, |l, b, d, step| {
        let key = healpix_nested(highest_nside, l, b);
        if !rows.contains_key(&key) {
            let mut found = None;
            for &(ns, start, end) in levels.iter().rev() {
                let pixel = healpix_nested(ns, l, b);
                let idx = if let Some((hp, _, _, _)) = &bayestar {
                    let slice = &hp[start..end];
                    let pos = slice.partition_point(|v| *v < pixel as f64);
                    (pos < slice.len() && slice[pos] as u64 == pixel).then_some(start + pos)
                } else if let Some((hp, _, _, _)) = &decaps {
                    let (mut lo, mut hi) = (start as u64, end as u64);
                    while lo < hi {
                        let mid = lo + (hi - lo) / 2;
                        if scalar(hp, mid)? < pixel as f64 {
                            lo = mid + 1;
                        } else {
                            hi = mid;
                        }
                    }
                    if lo < end as u64 && scalar(hp, lo)? as u64 == pixel {
                        Some(lo as usize)
                    } else {
                        None
                    }
                } else {
                    None
                };
                let Some(idx) = idx else {
                    continue;
                };
                let reliable = if let Some((_, min, max, converged)) = &bayestar {
                    if converged[idx] == 0.0 {
                        continue;
                    }
                    (min[idx], max[idx])
                } else if let Some((_, min, max, converged)) = &decaps {
                    if scalar(converged, idx as u64)? == 0.0 {
                        continue;
                    }
                    (scalar(min, idx as u64)?, scalar(max, idx as u64)?)
                } else {
                    continue;
                };
                let row = if source == Source::Bayestar {
                    data.slice(&[idx as u64, 0], &[1, edges.len() as u64])?
                } else {
                    data.slice(&[idx as u64, 0, 0], &[1, 1, edges.len() as u64])?
                };
                found = Some((row, reliable));
                break;
            }
            rows.insert(key, found);
        }
        Ok(rows
            .get(&key)
            .and_then(|r| r.as_ref())
            .and_then(|(row, rel)| density(&edges, row, *rel, d, step)))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn samples_synthetic_cartesian_and_decaps_maps() {
        if Api::global().is_err() {
            return;
        }
        let solution =
            crate::plate_solver::parse_solution(include_str!("../tests/fixtures/ngc281w_wcs.json"))
                .unwrap();
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        for (source, file) in [
            (Source::Leike, "dust_leike_synthetic.h5"),
            (Source::Decaps, "dust_decaps_synthetic.h5"),
        ] {
            let volume = sample_file(source, &root.join(file), &solution, 200.0, 20.0).unwrap();
            assert!(volume.sample(0.5, 0.5, 0.5) > 0.0);
            assert!(volume.dust_percentiles_pc[1] > volume.dust_percentiles_pc[0]);
        }
    }
    #[test]
    fn converts_cumulative_reddening_to_density() {
        let edges = [5.0, 10.0, 15.0];
        let row = [0.1, 0.2, 0.4];
        assert!(density(&edges, &row, (5.0, 15.0), 100.0, 10.0).unwrap() > 0.0);
        assert!(density(&edges, &row, (10.0, 15.0), 20.0, 1.0).is_none());
        assert_eq!(dm_to_pc(10.0), 1000.0);
    }
    #[test]
    fn reads_hdf5_runtime_fixture() {
        // Runtime availability is optional. The fixture can be supplied for integration testing.
        let Some(path) = std::env::var_os("DSOPUS_TEST_BAYESTAR") else {
            return;
        };
        let h5 = H5::open(Path::new(&path)).unwrap();
        let data = h5.api.dataset(h5.file, "/best_fit").unwrap();
        assert_eq!(data.dims.len(), 2);
        let info = h5.api.dataset(h5.file, "/pixel_info").unwrap();
        assert!(!info.field("nside").unwrap().is_empty());
        assert!(!h5
            .api
            .attribute(h5.file, "/pixel_info", "DM_bin_edges")
            .unwrap()
            .is_empty());
        assert_eq!(data.slice(&[0, 0], &[1, 1]).unwrap().len(), 1);
    }
    #[test]
    fn samples_real_bayestar_field_when_available() {
        let Some(path) = std::env::var_os("DSOPUS_TEST_BAYESTAR") else {
            return;
        };
        let solution =
            crate::plate_solver::parse_solution(include_str!("../tests/fixtures/ngc281w_wcs.json"))
                .unwrap();
        let volume =
            sample_file(Source::Bayestar, Path::new(&path), &solution, 2800.0, 40.0).unwrap();
        eprintln!("NGC 281, Bayestar dust percentiles: {:?}", volume.dust_percentiles_pc);
        assert!(volume.dust_percentiles_pc[0] < volume.dust_percentiles_pc[1]);
        assert!(volume.sample(0.5, 0.5, 0.5).is_finite());
    }
}
