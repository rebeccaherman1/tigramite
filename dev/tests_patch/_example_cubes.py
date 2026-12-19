"""The example shared by the tests of predictions as cubes (test_pred_cube, test_as_cube,
test_samples_cube, test_pca_cube): SST fields with land as X (EN_NDJ) and as a confounder Z
(EN_ASO), a PSL field (NAO_JFM) and an index (NAO_IDX) as Y, their GriddedDataFrame `df`, the
graph `g`, and two interventions `I` on X (none, and an SST pattern). Import with
`from _example_cubes import *` after _setup."""
import numpy as np, iris, iris.cube, iris.coords
from cf_units import Unit
from gridded_dataframe import GriddedDataFrame

T = 300; rng = np.random.default_rng(11)


def tc():
    """A yearly time coordinate with T points."""
    return iris.coords.DimCoord(np.arange(T) * 365.0, standard_name='time',
                                units=Unit('days since 1850-01-01', calendar='noleap'))


def field(data, lat, lon, name, units, mask=None):
    """A (time, lat, lon) cube with guessed cell bounds.

    Inputs:
        data: values (T, n_lat, n_lon).
        lat, lon: 1D axes.
        name, units: the cube's var_name and units.
        mask: optional (n_lat, n_lon) mask, e.g. land."""
    la = iris.coords.DimCoord(lat, standard_name='latitude', units='degrees'); la.guess_bounds()
    lo = iris.coords.DimCoord(lon, standard_name='longitude', units='degrees'); lo.guess_bounds()
    d = data if mask is None else np.ma.masked_array(data, mask=np.broadcast_to(mask, data.shape))
    return iris.cube.Cube(d, var_name=name, units=units, dim_coords_and_dims=[(tc(), 0), (la, 1), (lo, 2)])


# X: SST field with land; Z: fall SST; Y: PSL field (and a second Y: an index)
land = np.zeros((4, 5), bool); land[0, :2] = True; ocean = ~land.ravel()
Z = rng.normal(size=(T, 20)); X = 0.7 * Z + 0.7 * rng.normal(size=(T, 20))
B = np.outer(np.where(ocean, rng.normal(size=20), 0), rng.normal(size=12)) * 0.3   # true effect X -> Y
Y = X @ B + 0.1 * Z @ rng.normal(size=(20, 12)) + rng.normal(size=(T, 12))
Y2 = X[:, ocean].mean(1) * 0.5 + rng.normal(size=T)
cZ = field(Z.reshape(T, 4, 5), np.linspace(-15, 15, 4), np.arange(160, 260, 20.0), 'tos_fall', 'K', land)
cX = field(X.reshape(T, 4, 5), np.linspace(-15, 15, 4), np.arange(160, 260, 20.0), 'tos', 'K', land)
cY = field(Y.reshape(T, 3, 4), np.linspace(30, 70, 3), np.arange(-60, 0, 15.0), 'psl', 'hPa')
cY2 = iris.cube.Cube(Y2, var_name='nao', units='1', dim_coords_and_dims=[(tc(), 0)])
df = GriddedDataFrame.from_cubes([cZ, cX, cY, cY2], var_names=['EN_ASO', 'EN_NDJ', 'NAO_JFM', 'NAO_IDX'])
g = np.array([[[''], ['-->'], ['-->'], ['-->']], [['<--'], [''], ['-->'], ['-->']],
              [['<--'], ['<--'], [''], ['']], [['<--'], ['<--'], [''], ['']]], dtype='<U3')
pattern = np.where(land, np.nan, rng.normal(size=(4, 5)))       # an SST pattern (NaN over land)
I = np.vstack([np.zeros(int(ocean.sum())), df.gridded_data_to_vector('EN_NDJ', pattern)])
