import sys

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


def camber_thickness_extrema_from_curve_data(
    curve_data,
    deg=8,
    npts=2000,
    x_min=0.01,
    x_max=0.99
):
    """
    Returns max/min thickness and max camber for one airfoil.
    LE/TE excluded to avoid trivial zero thickness.
    """

    # extract parameters
    lwr_c = np.array([curve_data[f'lwr_c{i}'] for i in range(deg + 1)])
    upr_c = np.array([curve_data[f'upr_c{i}'] for i in range(deg + 1)])
    zeta = curve_data['zeta']

    # camber / thickness polynomials
    camber_poly = 0.5 * (upr_c + lwr_c)
    thickness_poly = upr_c - lwr_c

    # reconstruct curves
    xc, camber_curve = get_fast_spline(camber_poly, 0.0, npts)
    _, thickness_curve = get_fast_spline(thickness_poly, 2*zeta, npts)

    xc = np.asarray(xc)
    camber_curve = np.asarray(camber_curve)
    thickness_curve = np.asarray(thickness_curve)

    # mask LE/TE
    mask = (xc >= x_min) & (xc <= x_max)

    xc_m = xc[mask]
    camber_m = camber_curve[mask]
    thickness_m = thickness_curve[mask]

    # extrema
    i_tmax = np.argmax(thickness_m)
    i_tmin = np.argmin(thickness_m)
    i_cmax = np.argmax(np.abs(camber_m))

    return {
        "max_thickness": thickness_m[i_tmax],
        "x_tmax": xc_m[i_tmax],
        "min_thickness": thickness_m[i_tmin],
        "x_tmin": xc_m[i_tmin],
        "max_camber": camber_m[i_cmax],
        "x_cmax": xc_m[i_cmax]
    }


def one_off(file_path='Datasets/Airfoil/RAE2822.txt', deg=8, plot=True, header=False):
    print(f'Running {file_path}')
    curve_data, fit_data = fit_spline(file_path, 0.5, 1.0, deg, plot, False, header)
    [[lwr_corr_factor, upr_corr_factor], [lwr_sv, upr_sv], angle, [lwr_error, upr_error]] = fit_data

    print(curve_data)
    print(' Correlation Factor (lower, upper): ', lwr_corr_factor, upr_corr_factor)
    print('Mean Absolute Error (lower, upper): ', lwr_error, upr_error)
    return curve_data


def get_shape(file_path, N1=0.5, N2=1.0, overwrite=False, skip_header=False):
    angle = 0
    if skip_header:
        raw_df = pd.read_csv(file_path, header=None, sep=r'\s+', names=['x/c', 'y/c'], skiprows=1)
    else:
        raw_df = pd.read_csv(file_path, header=None, sep=r'\s+', names=['x/c', 'y/c'])
    df = raw_df.copy()

    # split df into upper and lower surface
    split = df['x/c'].idxmin()
    if df.iloc[split]['y/c'] != 0:
        # translate the leading edge to (0,0) and rotate the airfoil such that LE&TE are on y/c axis
        df, rot = __derotate_airfoil(df, split)
        angle = rot[2] * 180 / np.pi
        if angle > 180:
            angle -= 360

        # overwrite original airfoil coordinate file
        if overwrite:
            print(f'write de-rotated airfoil')
            df.to_csv(file_path, index=False, header=False, sep=' ')

    lwr_curve = df.iloc[:split + 1].iloc[::-1]
    lwr_curve.reset_index(drop=True, inplace=True)
    upr_curve = df.iloc[split:]
    upr_curve.reset_index(drop=True, inplace=True)

    # shift and scale to fit in range [0,1]
    lwr_curve, xmin_l, xmax_l = __scale_curve(lwr_curve)
    upr_curve, xmin_u, xmax_u = __scale_curve(upr_curve)

    # convert from airfoil curve to a shape function (assume a class function with N1:0.5 N2:1)
    lwr_shape, lwr_zeta = __get_shape(lwr_curve, N1, N2)
    upr_shape, upr_zeta = __get_shape(upr_curve, N1, N2)
    return lwr_shape, upr_shape


def fit_spline(file_path, N1=0.5, N2=1.0, deg=8, plot=False, overwrite=False, skip_header=False):
    angle = 0
    if skip_header:
        raw_df = pd.read_csv(file_path, header=None, sep=r'\s+', names=['x/c', 'y/c'], skiprows=1)
    else:
        raw_df = pd.read_csv(file_path, header=None, sep=r'\s+', names=['x/c', 'y/c'])
    df = raw_df.copy()

    # split df into upper and lower surface
    split = df['x/c'].idxmin()
    if df.iloc[split]['y/c'] != 0:
        # translate the leading edge to (0,0) and rotate the airfoil such that LE&TE are on y/c axis
        df, rot = __derotate_airfoil(df, split)
        angle = rot[2] * 180 / np.pi
        if angle > 180:
            angle -= 360

        # overwrite original airfoil coordinate file
        if overwrite:
            print(f'write de-rotated airfoil')
            df.to_csv(file_path, index=False, header=False, sep=' ')

    lwr_curve = df.iloc[:split + 1].iloc[::-1]
    lwr_curve.reset_index(drop=True, inplace=True)
    upr_curve = df.iloc[split:]
    upr_curve.reset_index(drop=True, inplace=True)

    # shift and scale to fit in range [0,1]
    lwr_curve, xmin_l, xmax_l = __scale_curve(lwr_curve)
    upr_curve, xmin_u, xmax_u = __scale_curve(upr_curve)

    # convert from airfoil curve to a shape function (assume a class function with N1:0.5 N2:1)
    lwr_shape, lwr_zeta = __get_shape(lwr_curve, N1, N2)
    upr_shape, upr_zeta = __get_shape(upr_curve, N1, N2)

    # get chebyshev polynomials
    lwr_c_poly, lwr_fit = __fit_chebyshev(lwr_shape, deg)
    upr_c_poly, upr_fit = __fit_chebyshev(upr_shape, deg)

    # # shift and descale to fit back to the original curve
    # lwr_curve = __descale_curve(lwr_curve, dx_l, dc_l)
    # upr_curve = __descale_curve(upr_curve, dx_l, dc_l)

    # evaluate the fit of chebyshev curve using correlation factor
    lwr_cheby_curve = get_spline(lwr_c_poly, lwr_zeta, lwr_curve['x/c'], N1, N2)
    upr_cheby_curve = get_spline(upr_c_poly, upr_zeta, upr_curve['x/c'], N1, N2)
    # lwr_cheby_curve = __descale_curve(lwr_cheby_curve, dx_l, dc_l)
    # upr_cheby_curve = __descale_curve(upr_cheby_curve, dx_l, dc_l)

    lwr_corr_factor = eval_spline(lwr_curve, lwr_cheby_curve)
    upr_corr_factor = eval_spline(upr_curve, upr_cheby_curve)
    # print(f'lower curve correlation factor: {lwr_corr_factor}')
    # print(f'upper curve correlation factor: {upr_corr_factor}')

    # evaluate the chebyshev polynomial using singular value  % wrong???
    lwr_sv = lwr_fit[2]
    upr_sv = upr_fit[2]

    # find mean square error of the fit
    lwr_error = np.mean(np.abs(lwr_curve['y/c'] - lwr_cheby_curve['y/c']))
    upr_error = np.mean(np.abs(upr_curve['y/c'] - upr_cheby_curve['y/c']))

    if plot:
        font = {'weight': 'bold', 'size': 'large'}

        # plot it
        plt.figure(figsize=(12, 3))
        plt.plot(lwr_cheby_curve['x/c'], lwr_cheby_curve['y/c'], 'ro', markersize=4, label='lower fitted curve')
        plt.plot(upr_cheby_curve['x/c'], upr_cheby_curve['y/c'], 'go', markersize=4, label='upper fitted curve')
        plt.plot(df['x/c'], df['y/c'], 'k', linewidth=2, label='original curve', zorder=3)
        plt.scatter(df['x/c'], df['y/c'], 20, marker='x', c='k', linewidths=5)

        plt.minorticks_on()
        plt.grid(which='major', linewidth=0.8, color='dimgray', zorder=1)
        plt.grid(which='minor', linewidth=0.6, color='darkgray', zorder=1)
        plt.xlabel('x/c', **font)
        plt.ylabel('y/c', **font)
        # plt.xlim([-0.01, 0.05])
        # plt.ylim([-0.05, 0.05])
        # plt.axis('equal')
        plt.legend(loc='upper right')
        plt.tight_layout()
        # plt.show()

        # plt.figure(figsize=(12, 3))
        # plt.minorticks_on()
        # plt.grid(which='major', linewidth=0.8, color='dimgray', zorder=1)
        # plt.grid(which='minor', linewidth=0.6, color='darkgray', zorder=1)
        # plt.plot(lwr_curve['x/c'][1::], (lwr_curve['y/c'][1::]-lwr_cheby_curve['y/c'][1::]), 'r', linewidth=2, label='lower surface fit')
        # plt.plot(upr_curve['x/c'][1::], (upr_curve['y/c'][1::]-upr_cheby_curve['y/c'][1::]), 'g', linewidth=2, label='upper surface fit')
        # # plt.title(f'Airfoil Fit')
        # plt.ticklabel_format(axis='y', style='sci', scilimits=(-4, -4))
        # plt.xlabel('x/c', **font)
        # plt.ylabel('Residual, chord length', **font)
        # plt.legend()
        # plt.tight_layout()
        # plt.show()

    # construct the output series
    curve_data = pd.Series()
    for i in range(deg + 1):
        curve_data[f'lwr_c{i}'] = lwr_c_poly[i]

    for i in range(deg + 1):
        curve_data[f'upr_c{i}'] = upr_c_poly[i]

    curve_data['zeta'] = (upr_zeta - lwr_zeta) / 2

    return curve_data, [[lwr_corr_factor, upr_corr_factor], [lwr_sv, upr_sv], angle, [lwr_error, upr_error]]


def fit_spline_single(file_path, N1=0.5, N2=1.0, deg=8, plot=False, overwrite=False, skip_header=False):
    angle = 0
    if skip_header:
        raw_df = pd.read_csv(file_path, header=None, sep=r'\s+', names=['x/c', 'y/c'], skiprows=1)
    else:
        raw_df = pd.read_csv(file_path, header=None, sep=r'\s+', names=['x/c', 'y/c'])
    df = raw_df.copy()

    # split df into upper and lower surface
    split = df['x/c'].idxmin()
    if df.iloc[split]['y/c'] != 0:
        # translate the leading edge to (0,0) and rotate the airfoil such that LE&TE are on y/c axis
        df, rot = __derotate_airfoil(df, split)
        angle = rot[2] * 180 / np.pi
        if angle > 180:
            angle -= 360

        # overwrite original airfoil coordinate file
        if overwrite:
            print(f'write de-rotated airfoil')
            df.to_csv(file_path, index=False, header=False, sep=' ')

    # lwr_curve = df.iloc[:split + 1].iloc[::-1]
    lwr_curve = df.iloc[:split + 1]
    # lwr_curve.reset_index(drop=True, inplace=True)
    upr_curve = df.iloc[split:]
    # upr_curve.reset_index(drop=True, inplace=True)

    # shift and scale to fit in range [0,1]
    lwr_curve, xmin_l, xmax_l = __scale_curve(lwr_curve)
    upr_curve, xmin_u, xmax_u = __scale_curve(upr_curve)
    ori_curve = pd.concat([lwr_curve, upr_curve], ignore_index=True)

    # convert from airfoil curve to a shape function (assume a class function with N1:0.5 N2:1)
    lwr_shape, zeta = __get_shape(lwr_curve, N1, N2)
    upr_shape, ____ = __get_shape(upr_curve, N1, N2)

    lwr_shape['S'] *= -1
    lwr_shape['x/c'] *= -1
    shape = pd.concat([lwr_shape, upr_shape], ignore_index=True)

    # trim to eliminate the edge points
    xx = shape['x/c']
    shape = shape[(xx.abs() >= 0.01) & (xx.abs() <= 0.99)]

    # find chebyshev polynomials using the least square fit
    c_poly, fit_data = np.polynomial.chebyshev.chebfit(shape['x/c'], shape['S'], deg, full=True)

    # evaluate the fit of chebyshev curve using correlation factor
    cheby_curve = get_spline_single(c_poly, zeta, ori_curve['x/c'], N1, N2)
    corr_factor = eval_spline(ori_curve, cheby_curve)
    print(f'fitted curve correlation factor: {corr_factor}')

    # find mean square error of the fit
    error = np.mean(np.abs(ori_curve['y/c'] - cheby_curve['y/c']))

    if plot:
        font = {'weight': 'bold', 'size': 'large'}

        # plot it
        plt.figure(figsize=(12, 3))
        plt.plot(cheby_curve['x/c'], cheby_curve['y/c'], 'ro', markersize=4, label='fitted curve')
        plt.plot(df['x/c'], df['y/c'], 'k', linewidth=2, label='original curve', zorder=3)
        plt.minorticks_on()
        plt.grid(which='major', linewidth=0.8, color='dimgray', zorder=1)
        plt.grid(which='minor', linewidth=0.6, color='darkgray', zorder=1)
        plt.xlabel('x/c', **font)
        plt.ylabel('y/c', **font)
        # plt.xlim([-0.01, 0.05])
        # plt.ylim([-0.05, 0.05])
        # plt.axis('equal')
        plt.legend(loc='upper right')
        plt.tight_layout()
        # plt.show()

        # plt.figure(figsize=(12, 3))
        # plt.minorticks_on()
        # plt.grid(which='major', linewidth=0.8, color='dimgray', zorder=1)
        # plt.grid(which='minor', linewidth=0.6, color='darkgray', zorder=1)
        # plt.plot(lwr_curve['x/c'][1::], (lwr_curve['y/c'][1::]-lwr_cheby_curve['y/c'][1::]), 'r', linewidth=2, label='lower surface fit')
        # plt.plot(upr_curve['x/c'][1::], (upr_curve['y/c'][1::]-upr_cheby_curve['y/c'][1::]), 'g', linewidth=2, label='upper surface fit')
        # # plt.title(f'Airfoil Fit')
        # plt.ticklabel_format(axis='y', style='sci', scilimits=(-4, -4))
        # plt.xlabel('x/c', **font)
        # plt.ylabel('Residual, chord length', **font)
        # plt.legend()
        # plt.tight_layout()
        # plt.show()

    # construct the output series
    curve_data = pd.Series()
    for i in range(deg + 1):
        curve_data[f'c{i}'] = c_poly[i]

    curve_data['zeta'] = zeta

    return curve_data, [corr_factor, angle, error]


# ============================ CHEBYSHEV POLYNOMIAL ============================
def __derotate_airfoil(df, split):
    # find leading edge and trailing edge coords
    end_i = len(df) - 1
    le_x, le_y = df.loc[split, 'x/c'], df.loc[split, 'y/c']
    te_x = (df.loc[end_i, 'x/c'] + df.loc[0, 'x/c']) / 2
    te_y = (df.loc[end_i, 'y/c'] + df.loc[0, 'y/c']) / 2

    # translate airfoil coord s.t. LE is at (0,0)
    df.loc[:, 'x/c'] -= le_x
    df.loc[:, 'y/c'] -= le_y

    # rotate airfoil coord s.t. TE(y/c) is 0
    angle = np.pi - np.arctan2(le_y - te_y, le_x - te_x)
    rotation_matrix = np.array([[np.cos(angle), np.sin(angle)],
                                [-np.sin(angle), np.cos(angle)]])
    rotated_df = np.dot(df[['x/c', 'y/c']], rotation_matrix)
    rotated_df = pd.DataFrame(rotated_df, columns=['x/c', 'y/c'])
    return rotated_df, [le_x, le_y, angle]


def __scale_curve(df):
    # scale x/c s.t. it ranges (0,1)
    x_min = df['x/c'].min()
    x_max = df['x/c'].max()
    df.loc[:, 'x/c'] -= x_min
    df.loc[:, 'x/c'] /= (x_max - x_min)
    return df, x_min, x_max


def __get_shape(df, N1=0.5, N2=1.0):
    # optimization
    df = df.copy()
    X = df['x/c'].to_numpy()
    Y = df['y/c'].to_numpy()

    # preprocess the point curve to fit shape function
    zeta = Y[-1]
    class_func = X**N1 * (1 - X)**N2 + 10e-10
    df['S'] = (Y - X*zeta) / class_func
    return df, zeta


def __fit_chebyshev(df, degree):
    # trim to eliminate the edge points
    df = df[df['x/c'] >= 0.01]
    df = df[df['x/c'] <= 0.99]

    # stretch x from (0,1) to (-1,1) for chebyshev fit
    x_fit = 2 * df['x/c'] - 1
    y_fit = df['S']

    # find chebyshev polynomials using the least square fit
    chebyshev_polynomials, fit_data = np.polynomial.chebyshev.chebfit(x_fit, y_fit, degree, full=True)
    # fit_data = [residuals, rank, singular_values, rcond]
    return chebyshev_polynomials, fit_data


# def __fit_bernstein(point_curve, degree):
#     return bernstein_polynomials, zeta, point_curve, fit_data


def __descale_curve(curve, dc):
    curve.loc[:, 'x/c'] *= dc
    return curve


def get_airfoil(airfoil_parameters, deg=8, n_points=200):
    try:
        lwr_c_poly = airfoil_parameters[0:deg + 1]
        upr_c_poly = airfoil_parameters[deg + 1:2 * deg + 2]
        zeta = airfoil_parameters.iloc[2 * (deg + 1)]
    except AttributeError:
        lwr_c_poly = airfoil_parameters[0:deg + 1]
        upr_c_poly = airfoil_parameters[deg + 1:2 * deg + 2]
        zeta = airfoil_parameters[2 * (deg + 1)]
    except Exception:
        sys.exit('ERROR: airfoil parameters unknown')

    lwr_curve = get_spline(lwr_c_poly, -zeta, n_points)
    lwr_curve = pd.Series({k: lwr_curve[k][::-1] for k in lwr_curve.index})
    upr_curve = get_spline(upr_c_poly, zeta, n_points)

    coords = pd.Series({k: lwr_curve[k] + upr_curve[k] for k in upr_curve.index})

    # remove duplicate 0, 0
    coords = coords.apply(lambda arr: arr[:n_points-1] + arr[n_points:])
    return coords


def get_spline(c_poly, zeta, n_points, N1=0.5, N2=1.0):
    if isinstance(n_points, int):
        # generate output curve with cosine distribution
        xc = (-np.cos(np.linspace(0, np.pi, n_points)) + 1) / 2
        xc = xc.tolist()
    else:
        xc = n_points
    cheby_shape = []
    yc = []

    # find y/c for each x/c
    for x in xc:
        class_func = x ** N1 * (1 - x) ** N2
        shape_func = 0
        # adding up n degrees of polynomials https://en.wikipedia.org/wiki/Chebyshev_polynomials
        # note: there are better way to get Tn, this is just easier for me
        for i, coeff in enumerate(c_poly):
            shape_func += coeff * np.cos(i * np.arccos(2 * x - 1))

        cheby_shape.append(shape_func)
        yc.append(shape_func * class_func + x * zeta)

    return pd.Series({'x/c': xc, 'y/c': yc, 'S': cheby_shape})


def get_spline_single(c_poly, zeta, n_points, N1=0.5, N2=1.0):
    if isinstance(n_points, int):
        # generate output curve with cosine distribution
        xc = (-np.cos(np.linspace(0, np.pi, n_points)) + 1) / 2
        xc = xc.tolist()
    else:
        xc = n_points
    cheby_shape = []
    yc = []

    # find y/c for each x/c
    for x in xc:
        class_func = x ** N1 * (1 - x) ** N2
        shape_func = 0
        # adding up n degrees of polynomials https://en.wikipedia.org/wiki/Chebyshev_polynomials
        # note: there are better way to get Tn, this is just easier for me
        for i, coeff in enumerate(c_poly):
            shape_func += coeff * np.cos(i * np.arccos(x))

        cheby_shape.append(shape_func)
        yc.append(shape_func * class_func + x * zeta)

    return pd.Series({'x/c': xc, 'y/c': yc, 'S': cheby_shape})


def get_fast_spline(airfoil_coefficients, n_points, N1=0.5, N2=1.0):
    if isinstance(n_points, int):
        # Cosine-spaced x/c
        xc = (-np.cos(np.linspace(0, np.pi, n_points)) + 1) / 2
    else:
        xc = np.asarray(n_points)

    # Get Chebyshev coefficients and TE thickness
    c_poly = airfoil_coefficients[:-1]
    zeta = airfoil_coefficients[-1]

    # Evaluate Chebyshev polynomials at 2x-1
    tx = 2 * xc - 1
    T = np.polynomial.chebyshev.chebvander(tx, len(c_poly) - 1)  # (N_points, degree)

    # Shape function at all points
    shape_func = T @ c_poly

    # Class function
    class_func = xc ** N1 * (1 - xc) ** N2

    # yc
    yc = shape_func * class_func + xc * zeta

    return xc, yc


def get_camber_thickness(airfoil_parameters, deg=8):
    """
    Given airfoil parameters in upper and lower surface, return in camber and thickness
    """
    lwr_c_poly = airfoil_parameters[0:deg + 1]
    upr_c_poly = airfoil_parameters[deg + 1:2 * deg + 2]
    zeta = airfoil_parameters[2 * (deg + 1)]

    lwr_c_poly, upr_c_poly = np.array(lwr_c_poly), np.array(upr_c_poly)
    camber_poly = 0.5 * (upr_c_poly + lwr_c_poly)
    thickness_poly = upr_c_poly - lwr_c_poly
    return camber_poly, thickness_poly, zeta


def get_upper_lower(airfoil_parameters, deg=8):
    """
    Given airfoil parameters in camber and thickness, return in upper and lower surface
    """
    camber_poly = airfoil_parameters[0:deg + 1]
    thickness_poly = airfoil_parameters[deg + 1:2 * deg + 2]
    zeta = airfoil_parameters[2 * (deg + 1)]

    camber_poly, thickness_poly = np.array(camber_poly), np.array(thickness_poly)
    lwr_c_poly = camber_poly + 0.5 * thickness_poly
    upr_c_poly = camber_poly - 0.5 * thickness_poly
    return lwr_c_poly, upr_c_poly, zeta


def get_airfoil_ct(camber_poly, thickness_poly, zeta):
    xc, cam_curve = get_fast_spline(camber_poly, 0, 100)
    xc, thk_curve = get_fast_spline(thickness_poly, 2 * zeta, 100)

    cam_curve = np.array(cam_curve)
    thk_curve = np.array(thk_curve)

    lwr_curve = cam_curve - 0.5 * thk_curve
    upr_curve = cam_curve + 0.5 * thk_curve
    return xc, lwr_curve, upr_curve


def eval_spline(original_curve, fitted_curve):
    true, pred = np.array(original_curve['y/c']), np.array(fitted_curve['y/c'])
    num = ((true - pred) ** 2).sum()
    den = ((true - np.average(true)) ** 2).sum()
    correlation_factor = -np.log10(num/den)  # correlation factor = -np.log(1-r2); r2 = 1-num/den
    return correlation_factor
