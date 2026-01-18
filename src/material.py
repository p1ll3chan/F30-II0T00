class Material:
    def __init__(self, E, nu=0.3, rho=0.0):
        """
        Linear Elastic Isotropic Material
        :param E: Young's Modulus
        :param nu: Poisson's Ratio
        :param rho: Density (optional, for dynamics/body forces)
        """
        self.E = float(E)
        self.nu = float(nu)
        self.rho = float(rho)
