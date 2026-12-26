"""Pilot data-generating mechanisms, in stable RNG stream order."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Scenario:
    name: str
    p: tuple[float, ...]
    q: tuple[float, ...] = ()
    rho: float = 0.0

    def truth(self, j):
        p = self.p[j]
        if not self.q:
            return {"p_tox": p}
        q = self.q[j]
        # The interaction cancels for scores (40, 100, 0, 60), even under E6.
        return {"p_tox": p, "q_eff": q, "utility": 40 - 40 * p + 60 * q}

    @property
    def optimal(self):
        doses = range(len(self.p))
        if not self.q:
            return 1 + min(doses, key=lambda j: abs(self.p[j] - 0.30))
        eligible = [j for j in doses if self.p[j] <= 0.35 and self.q[j] >= 0.25]
        return 1 + max(eligible, key=lambda j: self.truth(j)["utility"])


A = (
    Scenario("S1_d1_toxic", (0.30, 0.45, 0.60, 0.72, 0.82)),
    Scenario("S2_d2_steep", (0.12, 0.30, 0.50, 0.65, 0.80)),
    Scenario("S3_d3_balanced", (0.05, 0.15, 0.30, 0.45, 0.60)),
    Scenario("S4_d4_gradual", (0.04, 0.10, 0.18, 0.30, 0.48)),
    Scenario("S5_d5_safe", (0.03, 0.07, 0.12, 0.20, 0.30)),
    Scenario("S6_offtarget_gap", (0.18, 0.22, 0.26, 0.42, 0.58)),
)
B = (
    Scenario(
        "E1_plateau_d2", (0.05, 0.10, 0.22, 0.35, 0.50), (0.15, 0.45, 0.45, 0.45, 0.45)
    ),
    Scenario(
        "E2_umbrella_d3", (0.05, 0.10, 0.18, 0.30, 0.48), (0.15, 0.30, 0.55, 0.35, 0.20)
    ),
    Scenario(
        "E3_monotone_d4", (0.03, 0.08, 0.15, 0.25, 0.45), (0.10, 0.20, 0.35, 0.55, 0.58)
    ),
    Scenario("E4_flat_null_curse", (0.08, 0.12, 0.16, 0.20, 0.25), (0.35,) * 5),
    Scenario(
        "E5_early_d1_toxic",
        (0.15, 0.32, 0.50, 0.65, 0.80),
        (0.45, 0.48, 0.50, 0.52, 0.55),
    ),
    Scenario(
        "E6_corr_pos_d3",
        (0.05, 0.12, 0.20, 0.34, 0.52),
        (0.15, 0.35, 0.50, 0.52, 0.55),
        0.4,
    ),
)


def cells():
    for design in ("BOIN", "CFO"):
        for n in (24, 36):
            for scenario in A:
                yield "A", design, n, scenario
    for n in (36, 48):
        for scenario in B:
            yield "B", "BOIN12", n, scenario
