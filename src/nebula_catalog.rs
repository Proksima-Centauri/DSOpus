//! Literature distances for extended nebulae from the SIMBAD TAP service.
use crate::{
    astronomy::{CelestialCoordinates, DistanceEstimate, DistanceSource, Reliability},
    gaia::{angular_distance_deg, parse_csv_line},
    plate_solver::AstrometricSolution,
};
use std::time::Duration;

const ENDPOINTS: &[&str] = &[
    "https://simbad.cds.unistra.fr/simbad/sim-tap/sync",
    "https://simbad.idia.ac.za/simbad/sim-tap/sync",
    "https://simbad.cfa.harvard.edu/simbad/sim-tap/sync",
];
const NEBULA_TYPES: &[&str] = &[
    "GNe", "RNe", "HII", "PN", "SNR", "Cld", "MoC", "SFR", "EmN", "DNe", "Neb",
];
const GALAXY_TYPES: &[&str] = &["G", "GiG", "GiC", "GiP", "SyG", "Sy1", "Sy2", "SBG", "LSB", "EmG", "rG", "BiC"];

#[derive(Debug)]
pub struct ResolvedNebula {
    pub name: String,
    pub bibcode: String,
    pub distance: DistanceEstimate,
}

fn tap_query(query: &str) -> Result<String, String> {
    let mut last_error = String::new();
    for endpoint in ENDPOINTS {
        let response = ureq::get(endpoint)
            .timeout(Duration::from_secs(12))
            .query("REQUEST", "doQuery")
            .query("LANG", "ADQL")
            .query("FORMAT", "csv")
            .query("QUERY", query)
            .call()
            .map_err(|e| e.to_string())
            .and_then(|r| r.into_string().map_err(|e| e.to_string()));
        match response {
            Ok(csv) if !csv.trim_start().starts_with('<') && !csv.trim().is_empty() => {
                return Ok(csv)
            }
            Ok(_) => last_error = "serwer zwrócił nieprawidłową odpowiedź".into(),
            Err(e) => last_error = e.to_string(),
        }
    }
    Err(format!("Nie można połączyć się z SIMBAD: {last_error}"))
}

fn rows(csv: &str) -> Result<Vec<Vec<String>>, String> {
    let mut lines = csv.lines();
    let header = lines.next().ok_or("Pusta odpowiedź SIMBAD")?;
    if header.trim_start().starts_with('<') {
        return Err("SIMBAD zwrócił nieprawidłową odpowiedź".into());
    }
    Ok(lines
        .filter(|line| !line.trim().is_empty())
        .map(parse_csv_line)
        .collect())
}

fn escaped_literal(s: &str) -> String {
    format!("'{}'", s.replace('\'', "''"))
}

fn candidate_query(center: CelestialCoordinates, radius: f64, name: Option<&str>, object_types: &[&str]) -> String {
    let types = object_types
        .iter()
        .map(|t| escaped_literal(t))
        .collect::<Vec<_>>()
        .join(",");
    let (join, predicate) = match name {
        Some(name) => (
            " JOIN ident AS i ON i.oidref=b.oid".to_owned(),
            format!("i.id={}", escaped_literal(name)),
        ),
        None => (
            String::new(),
            format!(
                "1=CONTAINS(POINT('ICRS',b.ra,b.dec),CIRCLE('ICRS',{},{},{radius}))",
                center.ra_deg, center.dec_deg
            ),
        ),
    };
    format!("SELECT TOP 30 b.oid,b.main_id,b.ra,b.dec,b.otype FROM basic AS b{join} WHERE b.otype IN ({types}) AND {predicate}")
}

#[derive(Debug)]
struct Candidate {
    oid: u64,
    name: String,
    sky: CelestialCoordinates,
}

fn candidates(csv: &str, object_types: &[&str]) -> Result<Vec<Candidate>, String> {
    let mut result = Vec::new();
    for row in rows(csv)? {
        if row.len() < 5 {
            return Err("Nieprawidłowy rekord SIMBAD".into());
        }
        if !object_types.contains(&row[4].trim()) {
            continue;
        }
        let oid = row[0]
            .trim()
            .parse()
            .map_err(|_| "Nieprawidłowy identyfikator SIMBAD")?;
        let ra = row[2]
            .trim()
            .parse()
            .map_err(|_| "Nieprawidłowe RA SIMBAD")?;
        let dec = row[3]
            .trim()
            .parse()
            .map_err(|_| "Nieprawidłowe DEC SIMBAD")?;
        let sky = CelestialCoordinates::new(ra, dec).map_err(str::to_owned)?;
        if !result.iter().any(|c: &Candidate| c.oid == oid) {
            result.push(Candidate {
                oid,
                name: row[1].clone(),
                sky,
            });
        }
    }
    Ok(result)
}

fn distance_from_rows(csv: &str) -> Result<Option<(DistanceEstimate, String)>, String> {
    let mut values = Vec::new();
    for row in rows(csv)? {
        if row.len() < 7 {
            continue;
        }
        let number = |i: usize| row[i].trim().parse::<f64>().ok().filter(|v| v.is_finite());
        let Some(value) = number(0) else { continue };
        let scale = match row[1].trim().to_ascii_lowercase().as_str() {
            "pc" => 1.0,
            "kpc" => 1000.0,
            "mpc" => 1_000_000.0,
            _ => continue,
        };
        let pc = value * scale;
        if !pc.is_finite() || pc <= 0.0 {
            continue;
        }
        let quality = row[2].trim().to_ascii_uppercase();
        let rank = match quality.as_str() {
            "A" => 0,
            "B" => 1,
            "C" => 2,
            "" | "~" | "?" => 3,
            _ => continue,
        };
        let error = match (number(3), number(4)) {
            (Some(a), Some(b)) => Some(a.abs().max(b.abs()) * scale),
            (Some(a), None) | (None, Some(a)) => Some(a.abs() * scale),
            _ => None,
        };
        if error.is_some_and(|e| !e.is_finite() || e > pc * 0.5) || (rank == 3 && error.is_none()) {
            continue;
        }
        let bibcode = row[6].trim();
        if bibcode.is_empty() || bibcode == "~" {
            continue;
        }
        values.push((rank, error.map(|e| e / pc), pc, error, bibcode.to_owned()));
    }
    values.sort_by(|a, b| {
        a.0.cmp(&b.0).then_with(|| {
            a.1.unwrap_or(f64::INFINITY)
                .total_cmp(&b.1.unwrap_or(f64::INFINITY))
        })
    });
    let Some((rank, _, pc, error, bibcode)) = values.first() else {
        return Ok(None);
    };
    // Equally ranked measurements that strongly disagree do not establish a
    // usable distance for automatic placement.
    if values
        .iter()
        .any(|(r, _, d, _, _)| r == rank && (d / pc).max(pc / d) > 2.0)
    {
        return Ok(None);
    }
    let estimate = DistanceEstimate::new(
        Some(*pc),
        *error,
        DistanceSource::Catalog {
            catalog: "SIMBAD (CDS) literature distance",
        },
        Reliability::Medium,
    )
    .map_err(str::to_owned)?;
    Ok(Some((estimate, bibcode.clone())))
}

/// Resolve an explicitly named nebula, or a unique nebula very near the image
/// center. Verify the catalog position against the solved image before use.
pub fn resolve(
    solution: &AstrometricSolution,
    name: Option<&str>,
) -> Result<ResolvedNebula, String> {
    resolve_with(solution, name, tap_query)
}

fn resolve_with(
    solution: &AstrometricSolution,
    name: Option<&str>,
    query: impl FnMut(&str) -> Result<String, String>,
) -> Result<ResolvedNebula, String> {
    resolve_types(solution, name, NEBULA_TYPES, "mgławicy", query)
}

pub fn resolve_galaxy(solution: &AstrometricSolution, name: Option<&str>) -> Result<ResolvedNebula, String> {
    resolve_types(solution, name, GALAXY_TYPES, "galaktyki", tap_query)
}

fn resolve_types(
    solution: &AstrometricSolution,
    name: Option<&str>,
    types: &[&str],
    kind: &str,
    mut query: impl FnMut(&str) -> Result<String, String>,
) -> Result<ResolvedNebula, String> {
    let corner = solution.pixel_to_sky(0.0, 0.0).map_err(|e| e.to_string())?;
    let field_radius = angular_distance_deg(solution.center, corner);
    let search_radius = (field_radius * 0.15).clamp(0.005, 0.1);
    let name = name.map(str::trim).filter(|s| !s.is_empty());
    let csv = query(&candidate_query(solution.center, search_radius, name, types))?;
    let matches: Vec<_> = candidates(&csv, types)?
        .into_iter()
        .filter(|c| {
            if name.is_none() && angular_distance_deg(solution.center, c.sky) > search_radius {
                return false;
            }
            solution.sky_to_pixel(c.sky).is_ok_and(|p| {
                p[0] >= 0.0
                    && p[0] < solution.width as f64
                    && p[1] >= 0.0
                    && p[1] < solution.height as f64
            })
        })
        .collect();
    let candidate = match matches.as_slice() {
        [] => return Err(format!("Nie znaleziono {kind} w polu. Wpisz nazwę obiektu w polu SIMBAD.")),
        [candidate] => candidate,
        _ => return Err(format!("Kilka obiektów typu {kind} pasuje do pola. Podaj nazwę w SIMBAD.")),
    };
    let sql = format!(
        "SELECT dist,unit,qual,minus_err,plus_err,method,bibcode FROM mesDistance WHERE oidref={}",
        candidate.oid
    );
    let Some((distance, bibcode)) = distance_from_rows(&query(&sql)?)? else {
        return Err(format!(
            "SIMBAD nie podaje wystarczająco wiarygodnej odległości dla {}.",
            candidate.name
        ));
    };
    Ok(ResolvedNebula {
        name: candidate.name.clone(),
        bibcode,
        distance,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn resolves_galaxy_distance_with_galaxy_types() {
        let solution = crate::plate_solver::parse_solution(include_str!(
            "../tests/fixtures/ngc281w_wcs.json"
        )).unwrap();
        let result = resolve_types(&solution, Some("Test galaxy"), GALAXY_TYPES, "galaktyki", |sql| {
            if sql.contains("FROM basic") {
                assert!(sql.contains("'GiP'") && !sql.contains("'HII'"));
                Ok(format!("oid,main_id,ra,dec,otype\n123,Test galaxy,{},{},G\n",
                    solution.center.ra_deg, solution.center.dec_deg))
            } else {
                assert!(sql.contains("oidref=123"));
                Ok("dist,unit,qual,minus_err,plus_err,method,bibcode\n0.8,Mpc,B,-0.05,0.05,independent,ref\n".into())
            }
        }).unwrap();
        assert_eq!(result.distance.value_pc, Some(800_000.0));
    }
    #[test]
    fn resolves_named_nebula_inside_solved_image() {
        let solution =
            crate::plate_solver::parse_solution(include_str!("../tests/fixtures/ngc281w_wcs.json"))
                .unwrap();
        let mut calls = 0;
        let result = resolve_with(&solution, Some("NGC 281"), |sql| {
            calls += 1;
            if calls == 1 {
                assert!(sql.contains("i.id='NGC 281'"));
                Ok("oid,main_id,ra,dec,otype\n107865,\"NGC   281\",13.104583333333332,56.565,\"HII\"\n".into())
            } else {
                assert!(sql.contains("oidref=107865"));
                Ok("dist,unit,qual,minus_err,plus_err,method,bibcode\n3.1,\"kpc \",,-0.13,0.13,kin,2015AJ....150..147F\n".into())
            }
        }).unwrap();
        assert_eq!(calls, 2);
        assert_eq!(result.distance.value_pc, Some(3100.0));
        assert_eq!(result.bibcode, "2015AJ....150..147F");
    }
    #[test]
    fn converts_units_and_keeps_reference() {
        let csv =
            "dist,unit,qual,minus_err,plus_err,method,bibcode\n0.8,kpc,B,-0.1,0.2,kin,2020A&A123\n";
        let (d, bib) = distance_from_rows(csv).unwrap().unwrap();
        assert_eq!(d.value_pc, Some(800.0));
        assert_eq!(d.uncertainty_pc, Some(200.0));
        assert_eq!(bib, "2020A&A123");
    }
    #[test]
    fn rejects_unreliable_and_conflicting_distances() {
        let header = "dist,unit,qual,minus_err,plus_err,method,bibcode\n";
        assert!(distance_from_rows(&format!("{header}10,pc,E,,,x,ref\n"))
            .unwrap()
            .is_none());
        assert!(
            distance_from_rows(&format!("{header}100,pc,B,,,x,ref1\n1000,pc,B,,,x,ref2\n"))
                .unwrap()
                .is_none()
        );
        assert!(distance_from_rows(&format!("{header}0,pc,A,,,x,ref\n"))
            .unwrap()
            .is_none());
    }
    #[test]
    fn escapes_names_and_does_not_inject_adql() {
        assert_eq!(escaped_literal("Barnard's"), "'Barnard''s'");
    }
}
