import csv
from itertools import groupby
from pathlib import Path

import numpy as np
import pytest
from scipy.special import betaincc

from bootpsi.boin12 import (
    BOIN12Config,
    boin12_decision_table,
    boin12_design_params,
    boin12_next_dose,
    get_boin12_oc,
    select_boin12_obd,
)


def fixture(name):
    with (Path(__file__).parent / "fixtures" / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def test_table3():
    tab = boin12_decision_table()
    ref = fixture("lin2020-table3")
    assert len(tab) == len(ref) == 166
    for a, b in zip(tab, ref):
        assert (a.n, a.n_tox, a.n_resp) == tuple(
            int(b[k]) for k in ("n", "n_tox", "n_resp")
        )
        assert (str(int(a.score)) if a.admissible else "E") == b["score"]


def test_articles():
    c = BOIN12Config(0.35, 0.25, 10, est_method="observed")
    d = boin12_design_params(c)
    assert [round(d.lambda_e, 3), round(d.lambda_d, 3), d.u_low, d.u_benchmark] == [
        0.276,
        0.419,
        41.0,
        70.5,
    ]
    tab = {
        (a.n, a.n_tox, a.n_resp): round(a.desirability, 3)
        for a in boin12_decision_table()
    }
    assert [
        tab[k] for k in [(0, 0, 0), (3, 0, 0), (3, 1, 1), (3, 2, 0), (9, 3, 5)]
    ] == [0.295, 0.113, 0.156, 0.022, 0.208]
    s = select_boin12_obd([3, 3, 6, 12, 6], [0, 1, 1, 3, 3], [0, 1, 2, 6, 3], config=c)
    assert s.obd == 4
    np.testing.assert_array_equal(s.utility.round(1), [40, 46.7, 53.3, 60, 50])


def get(row, k):
    return [int(row[k + str(i)]) for i in range(1, 6)]


@pytest.mark.parametrize("method", ["posterior_mean", "observed", "tail_probability"])
def test_obd(method):
    c = BOIN12Config(0.35, 0.25, 10, est_method=method)
    rows = fixture("boin12_select_obd")
    assert len(rows) == 300
    for row in rows:
        assert select_boin12_obd(*(get(row, k) for k in "nyxz"), config=c).obd == int(
            row["obd_" + method]
        )


@pytest.mark.parametrize("backend", ["python", "numba"])
def test_rules(r, backend):
    if backend == "numba":
        pytest.importorskip("numba")
    u = r("set.seed(20261117);emit(runif(6000))").ravel()
    rows = [a for a in fixture("boin12_rules") if a["design"] == "BOIN12"]
    groups = 0
    for (scenario, tie, no, explore), g in groupby(
        rows,
        lambda a: tuple(
            a[k] for k in ("scenario", "tie_break", "no_candidate", "explore_from")
        ),
    ):
        groups += 1
        fx = list(g)
        p, q, start = (
            ([0.1, 0.2, 0.4, 0.55, 0.7], [0.05, 0.1, 0.3, 0.35, 0.4], 2)
            if scenario == "E"
            else ([0.25, 0.55, 0.67, 0.87, 0.95], [0.01, 0.55, 0.55, 0.55, 0.55], 1)
        )
        c = BOIN12Config(
            0.35,
            0.25,
            12,
            start_dose=start,
            tie_break=tie,
            no_candidate=no,
            explore_from=explore,
        )
        s = get_boin12_oc(p, c, len(fx), rng_uniforms=u, p_resp=q, backend=backend)
        for k in "nyxz":
            np.testing.assert_array_equal(s[k], [get(a, k) for a in fx])
        np.testing.assert_array_equal(
            s.cohorts_used, [int(a["cohorts_used"]) for a in fx]
        )
        np.testing.assert_array_equal(s.stop_reason, [a["stop_reason"] for a in fx])
    assert groups == 6 and len(rows) == 280


def test_nonadditive():
    table = boin12_decision_table(n_values=[3], u00=30, u11=50)
    assert len(table) == 20
    ub = 0.5 + 0.005 * (100 * 0.25 * 0.65 + 30 * 0.65 * 0.75 + 50 * 0.35 * 0.25)
    for row in table:
        q = (
            30 * (3 - row.n_resp - row.n_tox + row.n_tox_resp)
            + 100 * (row.n_resp - row.n_tox_resp)
            + 50 * row.n_tox_resp
        ) / 100
        assert abs(row.desirability - betaincc(1 + q, 4 - q, ub)) < 1e-13


def test_escalation(r):
    # Original functions, with base-R equivalents of dplyr verbs for hosts
    # where vctrs.dll cannot load. The ranking and decision expressions run in R.
    ref = r(
        """
library(BOIN)
tibble=data.frame
bind_rows=rbind
`%>%`=function(lhs,rhs) {
 call=substitute(rhs)
 eval(as.call(c(call[[1]],list(lhs),as.list(call[-1]))),parent.frame())
}
mutate=function(df,...) {
 expr=as.list(substitute(list(...)))[-1]
 for(nm in names(expr)) df[[nm]]=eval(expr[[nm]],df,parent.frame())
 df
}
rename=function(df,...){
 expr=as.list(substitute(list(...)))[-1]
 for(nm in names(expr))names(df)[names(df)==as.character(expr[[nm]])]=nm
 df
}
select=function(df,...)df[,as.character(substitute(list(...))[-1])]
tab=boin12_rds(c(0,3,6,9),.35,.25,u2=40,u3=60)
decisions=sapply(seq_len(nrow(tab)),function(i){
 n=tab$Patients[i]
 d=data.frame(Dose=rep(2,n),Toxicity=seq_len(n)<=tab$Toxicity[i],
              Efficacy=seq_len(n)<=tab$Efficacy[i])
 boin12_next_dose(d,3,36,phi_t=.35,phi_e=.25,u2=40,u3=60)$next_dose
})
emit(cbind(tab$RDS_x,decisions))
""",
        package="escalation",
    )
    tab = boin12_decision_table(reference="escalation")
    np.testing.assert_array_equal(ref[:, 0], np.nan_to_num(tab.score, nan=-1))
    c = BOIN12Config(0.35, 0.25, 12)
    for row, expected in zip(tab, ref[:, 1]):
        assert (
            boin12_next_dose(
                2,
                [0, row.n, 0],
                [0, row.n_tox, 0],
                [0, row.n_resp, 0],
                [0, min(row.n_tox, row.n_resp), 0],
                c,
                reference="escalation",
            )
            == expected
        )
