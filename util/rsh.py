"""Real spherical harmonics

I use the result of this script to find the real spherical harmonics formulas
for `src/embedding`.rs.
"""

from sympy import Symbol, Znm, cos, sin


def _main() -> None:
    _print_real_spherical_harmonic(0, 0)
    _print_real_spherical_harmonic(1, -1)
    _print_real_spherical_harmonic(1, 0)
    _print_real_spherical_harmonic(1, 1)
    _print_real_spherical_harmonic(2, -2)
    _print_real_spherical_harmonic(2, -1)
    _print_real_spherical_harmonic(2, 0)
    _print_real_spherical_harmonic(2, 1)
    _print_real_spherical_harmonic(2, 2)
    _print_real_spherical_harmonic(3, -3)
    _print_real_spherical_harmonic(3, -2)
    _print_real_spherical_harmonic(3, -1)
    _print_real_spherical_harmonic(3, 0)
    _print_real_spherical_harmonic(3, 1)
    _print_real_spherical_harmonic(3, 2)
    _print_real_spherical_harmonic(3, 3)


def _print_real_spherical_harmonic(n: int, m: int) -> None:
    theta = Symbol("theta", real=True)
    phi = Symbol("phi", real=True)

    a = Znm(n, m, theta, phi) / Znm(0, 0, theta, phi)

    # Fill the difference of the phase conventions between SymPy and o3nn.
    if m < 0:
        a *= -1
    if m > 0:
        a *= (-1) ** m

    a = a.expand(func=True)
    a = a.expand(complex=True)
    a = a.trigsimp()
    a = a.expand(trig=True)

    x = Symbol("x", real=True)
    y = Symbol("y", real=True)
    z = Symbol("z", real=True)

    a = a.subs(sin(theta) * sin(phi), x)
    a = a.subs(cos(theta), y)
    a = a.subs(sin(theta) * cos(phi), z)
    a = a.subs(sin(theta) ** 2, x**2 + z**2)

    a = a.factor()
    print(a)


if __name__ == "__main__":
    _main()
