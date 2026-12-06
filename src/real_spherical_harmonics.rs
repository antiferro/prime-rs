// Real spherical harmonics! (ie, no e^(imφ) version)
// Thanks to tenferro-sci-rs :D

use std::f64::consts::PI;

use tsci_specials::sph_legendre_p;

// Convert to the real version Ylm, and scale by 2√π to make it Y00 = 1.0.
pub fn real_spherical_harmonics(n: i32, m: i32, theta: f64, phi: f64) -> f64 {
    if m >= 1 {
        2.0 * PI.sqrt()
            * sph_legendre_p(n, m, theta)
            * (m as f64 * phi).cos()
            * 2.0f64.sqrt()
            * (if m % 2 == 0 { 1.0 } else { -1.0 })
    } else if m <= -1 {
        2.0 * PI.sqrt()
            * sph_legendre_p(n, -m, theta)
            * (-m as f64 * phi).sin()
            * 2.0f64.sqrt()
            * (if m % 2 == 0 { 1.0 } else { -1.0 })
    } else {
        2.0 * PI.sqrt() * sph_legendre_p(n, 0, theta)
    }
}
