"""Real spherical harmonics"""

from sympy import Integer, Symbol, Znm, atan, powsimp, simplify, sqrt, sqrtdenest, expand, collect, factor, cancel, powsimp, radsimp, atan2, trigsimp, expand_trig, atan, sin, cos, exp, pi
from sympy.core.assumptions import assumptions
from sympy.simplify.cse_main import opt_cse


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
    x = Symbol("x", zero=False, real=True)
    y = Symbol("y", zero=False, real=True)
    z = Symbol("z", zero=False, real=True)

    '''
    theta = atan2(-sqrt(z**2 + x**2), y)
    phi = atan2(x, z)

    a = Znm(n, m, theta, phi) / Znm(0, 0, theta, phi)
    a = simplify(a)
    a = expand_trig(a)
    a = simplify(a)
    a = expand(a, func=True)
    a = expand(a)
    a = factor(a)
    a = simplify(a, ratio=3)
    print(a)
    a = simplify(a, ratio=3)
    a = simplify(a)
    a = factor(a)
    a = a.replace(x ** 2 + y ** 2 + z ** 2, 1)
    a = radsimp(a)
    a = powsimp(a, force=True)
    a = factor(a)

    # print(simplify(simplify((Znm(1, 0, theta, phi) / norm).expand(func=True)).replace(x**2 + y**2 + z**2, Integer("1")), radsimp=True))
    '''

    theta = Symbol("θ", real=True)
    phi = Symbol("φ", real=True)

    a = Znm(n, m, theta, phi) / Znm(0, 0, theta, phi)

    if m < 0:
        a *= -1
    if m > 0:
        a *= (-1) ** m

    a = a.expand(func=True)
    a = a.expand(complex=True)
    a = a.trigsimp()
    a = a.expand(trig=True)
    
    a = a.subs(sin(theta) * sin(phi), y)
    a = a.subs(cos(theta), z)
    a = a.subs(sin(theta) * cos(phi), x)
    a = a.subs(sin(theta) ** 2, y**2 + x**2)
    a = a.factor()

    print(a)


if __name__ == "__main__":
    _main()
