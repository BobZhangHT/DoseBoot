import numpy as np
from conftest import datasets

from bootpsi.boin import BOINConfig, get_boin_boundary, get_boin_oc, select_boin_mtd


def test_boundaries(r):
    ref = r(
        """emit(do.call(rbind,lapply(c(.15,.20,.25,.30,.35),function(t)
do.call(rbind,lapply(c(FALSE,TRUE),function(extra){
 b=get.boundary(t,12,3,extrasafe=extra)
 cbind(t,extra,t(b$full_boundary_tab),if(extra)b$stop_boundary[2,] else -1,b$lambda_e,b$lambda_d)
})))))""",
        package="BOIN",
    )
    for rows in np.split(ref, 10):
        t, extra = rows[0, :2]
        b = get_boin_boundary(t, 12, extrasafe=bool(extra))
        np.testing.assert_array_equal(rows[:, 3:6], np.c_[b.b_e, b.b_d, b.b_elim])
        if extra:
            np.testing.assert_array_equal(rows[:, 6], b.stop_boundary)
        np.testing.assert_allclose(
            rows[0, 7:], [b.lambda_e, b.lambda_d], rtol=0, atol=1e-14
        )


def test_selection(r):
    rows = np.c_[datasets(200), np.arange(200) % 2, np.arange(200) // 2 % 2]
    ref = r(
        """emit(apply(read.table('input'),1,function(a)select.mtd(a[1],a[2:6],a[7:11],extrasafe=a[12],boundMTD=a[13])$MTD))""",
        rows,
        "BOIN",
    )
    for row, (dose,) in zip(rows, ref):
        assert (
            select_boin_mtd(
                row[0],
                row[1:6],
                row[6:11],
                extrasafe=bool(row[11]),
                bound_mtd=bool(row[12]),
            ).mtd
            or 99
        ) == dose


def test_trials(r):
    # Capture get.oc's local N, Y and dselect without changing the conduct loop.
    ref = r(
        """f=get.oc
body(f)=substitute({on.exit(emit(cbind(N,Y,dselect)));original},list(original=body(f)))
invisible(f(.30,c(.1,.2,.3,.45,.6),12,3,n.earlystop=12,extrasafe=TRUE,ntrial=100,seed=67))""",
        package="BOIN",
    )
    u = r("set.seed(67);emit(runif(3600))").ravel()
    s = get_boin_oc(
        [0.1, 0.2, 0.3, 0.45, 0.6],
        BOINConfig(0.3, 12, n_earlystop=12, extrasafe=True),
        100,
        rng_uniforms=u,
    )
    np.testing.assert_array_equal(np.c_[s.n, s.y, np.where(s.mtd, s.mtd, 99)], ref)
