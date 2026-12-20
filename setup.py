from setuptools import find_packages, setup

package_name = "quantum_ros"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(include=["quantum_ros", "quantum_ros.*"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Yeshwanth Guru",
    maintainer_email="g_yeshwanth@ch.students.amrita.edu",
    description="Latency-aware quantum planning for robot control loops, with a classical fallback.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "quantum_planner = quantum_ros.node:main",
        ],
    },
)
