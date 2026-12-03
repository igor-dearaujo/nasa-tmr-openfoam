### MY NOTES

Solver chosed (Steady-state compressible turbulent flow using RANS equations) => rhoSimpleFoam

Took a tutorial (squareBend) and copied to the base case using pyFoamCloneCase.py

**imported a mesh example (flatplate_clust2_3levelsdown_69x49.p3dfmt) using the utility plot3dToFoam:**
plot3dToFoam -case . -2D 1.0 ../../mesh/flatplate_clust2_3levelsdown_69x49.p3dfmt

Create time

Reading 1 blocks
block 0 nx:2 ny:69 nz:49
Reading block points
block 0:
Reading 6762 x coordinates...
Reading 6762 y coordinates...
Reading 6762 z coordinates...
Looking at cell 0 0 0 to determine orientation.
Right-handed block.

Merged points within 1e-15 distance. Merged from 6762 down to 6762 points.
Creating cells
Creating boundary patches
--> FOAM Warning :
    From Foam::polyMesh::polyMesh(const Foam::IOobject&, Foam::pointField&&, const Foam::cellShapeList&, const Foam::faceListList&, const Foam::wordList&, const Foam::wordList&, const Foam::word&, const Foam::word&, const Foam::wordList&, bool)
    in file meshes/polyMesh/polyMeshFromShapeMesh.C at line 640
    Found 6760 undefined faces in mesh; adding to default patch defaultFaces
Writing polyMesh
End

Mesh converted succesfully, warning with the axis, the case is defined in the x-z plane. Now we are using topo-set and createPatch to define our patches correctly.
topoSetDict was defined with subsets of faces based on the defaulGroup of faces that are the exterior boundaries.

After that we have to define a createPatchDict to define the patches:
-inlet
-outlet
-top
-symmetry
-plate

frontandback (defaultFaces) will be created after by relpacing the name directly in the polyMesh/boundaries file.

Now that our mesh is set we can focus on physics setting:

-Boundaries Conditions:
    M=0.2, ReL = 5 * 10e6 in L = 1, Tref = 540 R?
    We considered Pref = 101325 Pa

-inlet (Pt/pref = 1.02828, Tt/Tref = 1.008, 1 quantity from interior)
-outlet (p/pref = 1.0, other quantities from interior)
-top (farfield Rieman BC)
-symmetry (symmetry)
-plate (adiabatic solid wall)

to define the boundary conditions we had to change some boundary/initial condition dictionaries because the case was frist built with the kOmegaSST turbulence model

with that we have the following files in 0/ :
U p T alphat nut nuTilda

To follow nasa boundary conditions we used for example totalTemperature and totalPressure in the inlets (consequently pressureInletOutletVelocity for velocity inlet). For the outlet we normallt used fixedValue of the internalField. In the plate we set a noSlip condition for U, a zeroGradient for p and T. The top plane was set as a Rieman BC, which allows small exists and entries in the domain without undesired wave reflections, it is also called freestream BC (freestreamPressure, freestreamVelocity, ). For the turbulent quantities nut and nuTilda: for nuTilda we have used the nasa's recommendation of 3 * nu_inf, in the internal field and a fixedValue of 0 in the plate's wall. for nut we used the calculated bc in the top and inlet.

We had also to change parameters of the linear assembler and solvers:

in fvSchemes we introduced the terme to calculate spalar allmaras nuTilda (div(phi,nuTilda)    $bounded Gauss linearUpwind default;) We have also introduced a second order divergence operator using Gauss linearUpwind instead of simple upwind. We have introduced also the wall distance calculator term because the term is used to damp effects of turbulence near walls.

after the physics and solver settings were set, we passed to solving it and observating convergence. After that we used sampleDicts to create postProcessing functions to obtain quantities of interest to compare with nasa's solutions (examples are the plate wall Cf and Cd, as well as the boundary layer profiles of U, nut)

Now, it would be worthit to create a python script that automatically solves for all the meshes and do the comparison based in a baseCase (with that we can compare multiple turbulence models for example).

the steps are:
- have a baseCase OF setup with all files and a paste with all meshes in which the studies will be ran
- run OF commands -> mesh conversion, topoSet, createPatches, change defaultFaces type to empty,solve, post-process
- use python for data analysis and plotting