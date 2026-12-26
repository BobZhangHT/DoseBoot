import numpy as np
from conftest import datasets

from bootpsi.cfo import (
    CFOConfig,
    CFOTable,
    cfo_next,
    select_cfo_mtd,
    simulate_cfo_trial,
)


def test_next(r):
    gen = np.random.default_rng(456)
    rows = []
    for i in range(150):
        d = i % 5 + 1
        n = gen.integers(0, 4, 3) * 3
        n[1] = max(n[1], 3)
        y = gen.binomial(n, 0.22)
        if d == 1:
            n[0] = y[0] = -1
        if d == 5:
            n[2] = y[2] = -1
        rows.append([0.2 if i % 2 else 0.3, d, *y, *n])
    ref = r(
        """v=as.matrix(read.table("input"));v[v<0]=NA
emit(t(apply(v,1,function(a){
 s=CFO.next(a[1],a[3:5],a[6:8],a[2])
 c(match(s$decision,c('stop','stay','de-escalation','escalation')),s$nextdose,s$overtox)
})))""",
        rows,
        "CFO",
    )
    for (t, d, *a), expected in zip(rows, ref):
        a = [None if v < 0 else v for v in a]
        for table in [None, CFOTable(t, 9)]:
            s = cfo_next(t, a[:3], a[3:], d, table=table)
            assert [
                ("stop", "stay", "de-escalation", "escalation").index(s.decision) + 1,
                s.nextdose,
                s.overtox or -1,
            ] == list(expected), (t, d, a, s, expected)


def test_selection(r):
    rows = datasets(150)
    ref = r(
        """emit(apply(read.table("input"),1,function(a)CFO.selectmtd(a[1],a[2:6],a[7:11],verbose=FALSE)$MTD))""",
        rows,
        "CFO",
    )
    for a, (expected,) in zip(rows, ref):
        assert (select_cfo_mtd(a[0], a[1:6], a[6:]).mtd or 99) == expected


def test_trials(r):
    ref = r(
        """emit(t(sapply(1:60,function(i){
 s=CFO.simu('CFO',.3,c(.1,.2,.3,.45,.6),ncohort=8,cohortsize=3,seed=i)
 # R's size-one binomial inverts the smaller tail.
 set.seed(i)
 p=rep(c(.1,.2,.3,.45,.6)[s$cohortdose],each=3)
 u=runif(length(p))
 u=ifelse(p<=.5,1-u,u)
 stopifnot(all((u<p)==s$patientDLT))
 c(s$npatients,s$ntox,s$MTD,s$cohortdose,u,rep(0,24-length(u)))
})))""",
        package="CFO",
    )
    for row in ref:
        s = simulate_cfo_trial(
            [0.1, 0.2, 0.3, 0.45, 0.6],
            CFOConfig(0.3, 8),
            rng_uniforms=row[19:],
        )
        np.testing.assert_array_equal(
            np.r_[s.n, s.y, s.mtd or 99, s.cohortdose], row[:19]
        )
