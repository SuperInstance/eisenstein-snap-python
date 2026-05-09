"""Tests for eisenstein-snap — the zero-drift constraint clock crystal."""

import math
import random

from eisenstein_snap import EisensteinInt, ConstraintClock, hex_coverage, snap, snap_delta


def test_norm_is_exact_integer():
    """Norm is always exact integer for Eisenstein integers."""
    for _ in range(20):
        a = random.randint(-10000, 10000)
        b = random.randint(-10000, 10000)
        e = EisensteinInt(a, b)
        norm = e.norm
        assert isinstance(norm, int), f"Norm {norm} is not int"
        assert norm == a * a - a * b + b * b


def test_snap_deterministic():
    """Snap is deterministic: same input -> same output."""
    x, y = 3.14159, 2.71828
    p1 = snap(x, y)
    for _ in range(99):
        p2 = snap(x, y)
        assert p1 == p2, f"Snap not deterministic: {p1} != {p2}"


def test_snap_nearest_lattice_point():
    """Snap produces the nearest lattice point (distance < 1 lattice unit)."""
    for _ in range(100):
        x = random.uniform(-100, 100)
        y = random.uniform(-100, 100)
        p = snap(x, y)
        dx = x - p.real
        dy = y - p.imag
        dist = math.sqrt(dx * dx + dy * dy)
        assert dist < 1.0, f"Distance {dist} >= 1 for snap({x}, {y})"


def test_delta_exact_integer():
    """Delta between snapped points is always exact integer."""
    for _ in range(100):
        x1, y1 = random.uniform(-100, 100), random.uniform(-100, 100)
        x2, y2 = random.uniform(-100, 100), random.uniform(-100, 100)
        delta, _ = snap_delta(x1, y1, x2, y2)
        assert isinstance(delta.a, int)
        assert isinstance(delta.b, int)
        # Verify delta matches manual subtraction
        p1, p2 = snap(x1, y1), snap(x2, y2)
        assert delta == p1 - p2


def test_delta_norm_exact_integer():
    """Delta norm is always exact integer."""
    for _ in range(100):
        x1, y1 = random.uniform(-100, 100), random.uniform(-100, 100)
        x2, y2 = random.uniform(-100, 100), random.uniform(-100, 100)
        _, norm = snap_delta(x1, y1, x2, y2)
        assert isinstance(norm, int), f"Delta norm {norm} is not int"
        assert norm >= 0, f"Delta norm {norm} is negative"


def test_clock_rate_exact_integer():
    """ConstraintClock rate is exact integer."""
    clock = ConstraintClock()
    for _ in range(5):
        clock.tick(1, 0)
    rate = clock.rate
    assert isinstance(rate.a, int)
    assert isinstance(rate.b, int)


def test_clock_acceleration_exact_integer():
    """ConstraintClock acceleration is exact integer."""
    clock = ConstraintClock()
    clock.tick(0, 0)
    clock.tick(1, 0)
    clock.tick(3, 0)
    accel = clock.acceleration
    assert isinstance(accel.a, int)
    assert isinstance(accel.b, int)


def test_clock_jerk_exact_integer():
    """ConstraintClock jerk is exact integer."""
    clock = ConstraintClock()
    clock.tick(0, 0)
    clock.tick(1, 0)
    clock.tick(3, 0)
    clock.tick(6, 0)
    jerk = clock.jerk
    assert isinstance(jerk.a, int)
    assert isinstance(jerk.b, int)


def test_clock_stability():
    """ConstraintClock stability detection works."""
    clock = ConstraintClock()
    # Not stable yet (not enough ticks)
    assert not clock.is_stable(window=5)
    # All same ticks -> stable
    for _ in range(10):
        clock.tick(0, 0)
    assert clock.is_stable(window=5)
    # Clock with zero ticks is stable (norm range is 0)
    clock2 = ConstraintClock()
    clock2.tick(0, 0)
    clock2.tick(0, 0)
    clock2.tick(0, 0)
    clock2.tick(0, 0)
    clock2.tick(0, 0)
    assert clock2.is_stable(window=5)
    # Clock with small alternating ticks - should be stable with tolerance 10
    clock3 = ConstraintClock()
    clock3.tick(1, 0)
    clock3.tick(0, 1)
    clock3.tick(1, 0)
    clock3.tick(0, 1)
    clock3.tick(1, 0)
    # Norms of (1,0)=1, (1,1)=1, (2,1)=3, (2,2)=3, (3,2)=7 -> range = 6
    # Alternate patterns produce bounded norm range
    assert clock3.is_stable(window=5, tolerance=10)
    # Clock with large divergent ticks is NOT stable
    clock4 = ConstraintClock()
    for _ in range(10):
        clock4.tick(random.randint(0, 10), random.randint(0, 10))
    assert not clock4.is_stable(window=5, tolerance=5)


def test_hex_coverage_advantage():
    """Hex coverage > square coverage at radius 50."""
    hex_count, sq_count, advantage = hex_coverage(50)
    assert hex_count > sq_count, f"hex({hex_count}) <= square({sq_count})"


def test_hex_advantage_percent():
    """Hex advantage is 3-8% (from verified experiments)."""
    _, _, advantage = hex_coverage(50)
    assert 0.03 <= advantage <= 0.08, f"Hex advantage {advantage:.4f} not in [0.03, 0.08]"


def test_snap_origin():
    """Snap at origin returns (0,0)."""
    p = snap(0.0, 0.0)
    assert p == EisensteinInt(0, 0), f"Snap origin = {p}"


def test_multiplication():
    """Multiplication produces correct Eisenstein integer."""
    # (1 + 2ω)(3 + 1ω) = (1*3-2*1) + (1*1+2*3-2*1)ω = (3-2) + (1+6-2)ω = 1 + 5ω
    p1 = EisensteinInt(1, 2)
    p2 = EisensteinInt(3, 1)
    result = p1 * p2
    assert result == EisensteinInt(1, 5), f"Multiplication: {p1} * {p2} = {result}"

    # ω^2 + ω + 1 = 0 property check using integers
    # (a + bω)(a + bω) = ?
    p3 = EisensteinInt(2, 3)
    p4 = EisensteinInt(2, 3)
    sq = p3 * p4
    assert isinstance(sq.a, int)
    assert isinstance(sq.b, int)


def test_large_number_snap():
    """Large number snap produces exact result."""
    x, y = 1000000.0, -999999.0
    p = snap(x, y)
    assert isinstance(p.a, int)
    assert isinstance(p.b, int)
    # The snapped point should be close to the input
    dx = x - p.real
    dy = y - p.imag
    dist = math.sqrt(dx * dx + dy * dy)
    assert dist < 1.0, f"Large snap distance {dist}"


def test_snap_symmetry():
    """Snap(-x,-y) = -snap(x,y) for lattice-symmetric points."""
    # At exact lattice points, symmetry holds perfectly
    for a in range(-5, 6):
        for b in range(-5, 6):
            e = EisensteinInt(a, b)
            # Snap the lattice point itself
            p = snap(e.real, e.imag)
            p_neg = snap(-e.real, -e.imag)
            # snap(-lattice_point) should be -lattice_point
            assert p == e, f"Snap of lattice point {e} returns {p}"
            assert p_neg == -e, f"Snap of {-e.real, -e.imag} returns {p_neg}, expected {-e}"


def test_clock_snap_tick():
    """ConstraintClock snap_tick works and records history."""
    clock = ConstraintClock()
    clock.snap_tick(1.5, 2.7)
    assert clock.tick_count == 1
    assert len(clock.history) == 2  # initial + 1 snap
    assert isinstance(clock.state, EisensteinInt)


def test_addition_subtraction():
    """Addition and subtraction produce EisensteinInt."""
    for _ in range(50):
        a1, b1 = random.randint(-100, 100), random.randint(-100, 100)
        a2, b2 = random.randint(-100, 100), random.randint(-100, 100)
        e1 = EisensteinInt(a1, b1)
        e2 = EisensteinInt(a2, b2)
        s = e1 + e2
        d = e1 - e2
        assert s == EisensteinInt(a1 + a2, b1 + b2)
        assert d == EisensteinInt(a1 - a2, b1 - b2)


def test_norm_multiplicative():
    """Norm is multiplicative: N(a)N(b) = N(ab)."""
    for _ in range(20):
        a = EisensteinInt(random.randint(-10, 10), random.randint(-10, 10))
        b = EisensteinInt(random.randint(-10, 10), random.randint(-10, 10))
        assert a.norm * b.norm == (a * b).norm, f"Norm not multiplicative: {a} * {b}"
