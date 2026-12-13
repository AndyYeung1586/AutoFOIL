def test_core_modules_import():
    import src.run_xfoil  # noqa: F401
    import src.sweep  # noqa: F401
    import src.xfoil_job_monitor  # noqa: F401
    import src.xfoil_plotter  # noqa: F401
    import src.xfoil_sampler  # noqa: F401


def test_examples_import():
    import examples.convert_all  # noqa: F401
    import examples.fit_spline  # noqa: F401
    import examples.job_monitor  # noqa: F401
    import examples.plot_dataset  # noqa: F401
    import examples.run_polar  # noqa: F401
    import examples.sobol_space  # noqa: F401
    import examples.sweep  # noqa: F401
