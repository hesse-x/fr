"""Equation-independent Cartesian tensor-product FR in one to three dimensions."""
from dataclasses import dataclass
import math
import torch
from .operators import operators, overintegration


@dataclass(frozen=True)
class Face:
    """A state trace and its physical flux in the positive coordinate direction."""
    state: torch.Tensor
    flux: torch.Tensor
    coords: tuple | None = None


def central(minus, plus, axis):
    return .5*(minus.flux+plus.flux)


def rusanov_flux(speed):
    """Build a numerical_flux callback from speed(U,axis)."""
    return lambda minus, plus, axis: .5*(minus.flux+plus.flux)-.5*torch.maximum(speed(minus.state,axis),speed(plus.state,axis))[...,None]*(plus.state-minus.state)


class CartesianFR:
    """Layout [*element_axes, *solution_point_axes, variables].

    flux(U,axis) evaluates volume flux. face_flux(U,axis) evaluates physical
    face flux (defaults to flux). numerical_flux(minus,plus,axis) combines
    Face objects. Alternatively flux_pair(Fminus,Fplus) combines only flux
    tensors. Minus always denotes the geometrically lower-coordinate side.

    boundary(coords,inside,axis,side,t) returns an exterior state, where side
    is -1 or +1. Periodic axes bypass this callback. All fluxes use the
    positive coordinate direction, including the lower domain boundary.
    Optional source(coords,U,t) returns a volume source of the same state shape.
    Optional edges supplies one increasing cell-edge array per axis (None
    selects uniform edges). Local derivatives, quadrature and CFL use widths;
    h retains mean widths for compatibility with existing uniform-grid cases.
    Optional active_cells marks fluid elements on nonperiodic grids.
    solid_boundary supplies the exterior trace at a fluid–solid face.
    anti_alias selects 'none' (default), 'flux', 'surf-flux', or their
    comma-separated combination. Gauss overintegration and L2 projection
    leave solution DOFs unchanged. quadrature_order is the Gauss point count
    per direction (default ceil((3*p+1)/2)); sources are not dealiased.
    """
    def __init__(self, cells, bounds, p=3, *, flux, numerical_flux=None,
                 flux_pair=None, face_flux=None, boundary=None, periodic=False,
                 speed=None, source=None, device='cpu', edges=None,
                 anti_alias='none', quadrature_order=None,
                 active_cells=None, solid_boundary=None):
        self.cells = tuple(cells)
        self.bounds = tuple(tuple(b) for b in bounds)
        self.dim, self.p, self.device = len(self.cells), p, device
        if self.dim not in (1,2,3) or len(self.bounds) != self.dim:
            raise ValueError('provide 1, 2 or 3 cell counts and matching bounds')
        if any(not isinstance(n,int) or n<1 for n in self.cells) or not isinstance(p,int) or p<0:
            raise ValueError('positive integer cell counts and integer p>=0 required')
        if any(len(b)!=2 or not all(math.isfinite(x) for x in b) or b[1]<=b[0] for b in self.bounds):
            raise ValueError('bounds must be finite increasing pairs')
        self.periodic = (periodic,)*self.dim if isinstance(periodic,bool) else tuple(periodic)
        if len(self.periodic)!=self.dim:
            raise ValueError('one periodic flag per direction required')
        if not all(self.periodic) and boundary is None:
            raise ValueError('nonperiodic axes require an exterior-state boundary callback')
        if (numerical_flux is None) == (flux_pair is None):
            raise ValueError('provide exactly one of numerical_flux or flux_pair')
        self.flux = flux
        self.face_flux = flux if face_flux is None else face_flux
        self.numerical_flux = numerical_flux if numerical_flux is not None else lambda m,p,a: flux_pair(m.flux,p.flux)
        self.boundary, self.speed, self.source = boundary, speed, source
        self.z,self.w,self.D,self.L,self.R,self.gl,self.gr = operators(p,device)
        if not isinstance(anti_alias, str):
            raise ValueError('anti_alias must be none, flux, surf-flux, or flux, surf-flux')
        options = {s.strip() for s in anti_alias.split(',')}
        if options == {'none'}:
            options = set()
        if not options <= {'flux', 'surf-flux'}:
            raise ValueError('unknown anti_alias option')
        self.anti_alias = frozenset(options)
        # Integrate quadratic flux times a degree-p test function exactly.
        nq = (3*p+2)//2 if quadrature_order is None else quadrature_order
        if not isinstance(nq, int) or nq < p+1:
            raise ValueError('quadrature_order must be an integer at least p+1')
        self.quadrature_order = nq
        if options:
            self.qz,self.qw,self.interpolation,self.projection = overintegration(p,nq,device)
        self.h = tuple((b-a)/n for n,(a,b) in zip(self.cells,self.bounds))
        if edges is not None and len(edges) != self.dim:
            raise ValueError('one edge array per direction required')
        self.edges = []
        for axis, (n, (a, b)) in enumerate(zip(self.cells, self.bounds)):
            values = None if edges is None else edges[axis]
            edge = (torch.linspace(a, b, n+1, dtype=torch.float64, device=device)
                    if values is None else torch.as_tensor(values, dtype=torch.float64, device=device))
            if (edge.ndim != 1 or edge.numel() != n+1 or not bool(torch.isfinite(edge).all())
                    or not bool((edge[1:] > edge[:-1]).all())
                    or not math.isclose(float(edge[0]), a, abs_tol=1e-12)
                    or not math.isclose(float(edge[-1]), b, abs_tol=1e-12)):
                raise ValueError('edges must increase strictly and match cell counts and bounds')
            self.edges.append(edge)
        self.widths = tuple(e[1:]-e[:-1] for e in self.edges)
        self.nonuniform = edges is not None
        self.shape = self.cells+(p+1,)*self.dim
        coords=[]
        for axis,(n,(a,b),h) in enumerate(zip(self.cells,self.bounds,self.h)):
            eshape=[1]*(2*self.dim)
            nshape=eshape.copy()
            eshape[axis]=n
            nshape[self.dim+axis]=p+1
            center=(self.edges[axis][:-1]+self.edges[axis][1:])/2
            coords.append((center.reshape(eshape)+self.widths[axis].reshape(eshape)/2*self.z.reshape(nshape)).expand(self.shape))
        self.coords=tuple(coords)
        weights=torch.ones((p+1,)*self.dim,dtype=torch.float64,device=device)
        for axis in range(self.dim):
            shape=[1]*self.dim
            shape[axis]=p+1
            weights=weights*self.w.reshape(shape)
        self.weights=weights
        self.active_cells = None
        if active_cells is not None:
            if any(self.periodic) or not callable(solid_boundary):
                raise ValueError('active cells require a nonperiodic grid and a solid boundary callback')
            self.active_cells = torch.as_tensor(active_cells, dtype=torch.bool, device=device).clone()
            if self.active_cells.shape != self.cells or not bool(self.active_cells.any()):
                raise ValueError('active cells must match the cell grid and include fluid')
            self.active_dofs = self.active_cells.reshape(self.cells+(1,)*(self.dim+1))
            self.solid_faces = []
            self.solid_boundary = solid_boundary
            for axis in range(self.dim):
                active = self.active_cells.movedim(axis, 0)
                self.solid_faces.append((
                    torch.where(active[:-1] & ~active[1:]),
                    torch.where(active[1:] & ~active[:-1]),
                ))
        # Cache physical face coordinates in each axis's oriented layout.
        self.face_coords=[]
        self.trace_coords=[]
        for axis in range(self.dim):
            perm=self._permutation(axis)[:-1]
            pair=[]
            full_pair=[]
            for side,vector,index in ((-1,self.L,0),(1,self.R,-1)):
                values=[]
                for j,x in enumerate(self.coords):
                    value=self._trace(x.permute(perm),vector)
                    if j==axis:
                        positions=self.edges[axis][:-1] if side == -1 else self.edges[axis][1:]
                        value=positions.reshape((self.cells[axis],)+(1,)*(value.ndim-1)).expand_as(value)
                    values.append(value)
                full_pair.append(tuple(values))
                pair.append(tuple(v[index] for v in values))
            self.face_coords.append(pair)
            self.trace_coords.append(full_pair)

    def _permutation(self, axis):
        rest=[a for a in range(self.dim) if a!=axis]
        return [axis]+rest+[self.dim+axis]+[self.dim+a for a in rest]+[2*self.dim]

    def cell_width(self, axis, variables=True):
        """Physical widths broadcast over state (or scalar grid) layout.

        h retains mean widths for compatibility; use this for local metrics.
        """
        if not self.nonuniform:
            return self.h[axis]
        shape = [1]*(2*self.dim+int(variables))
        shape[axis] = self.cells[axis]
        return self.widths[axis].reshape(shape)

    def _trace(self,A,vector):
        return (A.movedim(self.dim,-1)*vector).sum(-1)

    def _face(self,U,axis,coords=None):
        return Face(U,self.face_flux(U,axis),coords)

    @staticmethod
    def _tensor_map(A, matrix, axes):
        for axis in axes:
            A = (A.movedim(axis,-1) @ matrix.T).movedim(-1,axis)
        return A

    def rhs(self,U,t=0.):
        if U.ndim != 2*self.dim+1 or tuple(U.shape[:-1]) != self.shape:
            raise ValueError(f'expected state shape {self.shape} + (variables,)')
        out=torch.zeros_like(U)
        volume_aa = 'flux' in self.anti_alias
        surface_aa = 'surf-flux' in self.anti_alias and self.dim > 1
        constant_cells = self.p == 0 and not (volume_aa or surface_aa)
        Q = self._tensor_map(U,self.interpolation,range(self.dim,2*self.dim)) if volume_aa else None
        for axis,h in enumerate(self.h):
            perm=self._permutation(axis)
            A=U.permute(perm)
            if constant_cells:
                ul = ur = A.squeeze(self.dim)
            else:
                if volume_aa:
                    Fq=self.flux(Q.permute(perm),axis)
                    F=self._tensor_map(Fq,self.projection,range(self.dim,2*self.dim))
                else:
                    F=self.flux(A,axis)
                ul,ur=self._trace(A,self.L),self._trace(A,self.R)
                fl,fr=self._trace(F,self.L),self._trace(F,self.R)
            cl,cr=self.trace_coords[axis]
            if surface_aa:
                face_axes=range(self.dim,2*self.dim-1)
                ul=self._tensor_map(ul,self.interpolation,face_axes)
                ur=self._tensor_map(ur,self.interpolation,face_axes)
                cl=tuple(self._tensor_map(x,self.interpolation,face_axes) for x in cl)
                cr=tuple(self._tensor_map(x,self.interpolation,face_axes) for x in cr)
            minus, plus = ur[:-1], ul[1:]
            cm, cp = tuple(x[:-1] for x in cr), tuple(x[1:] for x in cl)
            if self.active_cells is not None:
                lower, upper = self.solid_faces[axis]
                if lower[0].numel():
                    plus = plus.clone()
                    plus[lower] = self.solid_boundary(tuple(x[lower] for x in cm), minus[lower], axis, 1, t)
                if upper[0].numel():
                    minus = minus.clone()
                    minus[upper] = self.solid_boundary(tuple(x[upper] for x in cp), plus[upper], axis, -1, t)
            interior=self.numerical_flux(self._face(minus,axis,cm),self._face(plus,axis,cp),axis)
            if self.periodic[axis]:
                seam=self.numerical_flux(self._face(ur[-1],axis,tuple(x[-1] for x in cr)),self._face(ul[0],axis,tuple(x[0] for x in cl)),axis)
                left,right=seam,seam
            else:
                coords_l,coords_r=(tuple(x[0] for x in cl),tuple(x[-1] for x in cr)) if surface_aa else self.face_coords[axis]
                exterior_l=self.boundary(coords_l,ul[0],axis,-1,t)
                exterior_r=self.boundary(coords_r,ur[-1],axis,1,t)
                left=self.numerical_flux(self._face(exterior_l,axis,coords_l),self._face(ul[0],axis,coords_l),axis)
                right=self.numerical_flux(self._face(ur[-1],axis,coords_r),self._face(exterior_r,axis,coords_r),axis)
            common=torch.cat((left[None],interior,right[None]),0)
            inverse=[perm.index(i) for i in range(U.ndim)]
            if constant_cells:
                # With one point the volume flux cancels between the two corrections.
                difference = (common[1:] - common[:-1]).unsqueeze(self.dim).permute(inverse)
                out = out - difference / self.cell_width(axis)
                continue
            if surface_aa:
                common=self._tensor_map(common,self.projection,face_axes)
            deriv=(F.movedim(self.dim,-1)@self.D.T).movedim(-1,self.dim)
            shape=[1]*A.ndim
            shape[self.dim]=self.p+1
            deriv=deriv+self.gl.reshape(shape)*(common[:-1]-fl).unsqueeze(self.dim)
            deriv=deriv+self.gr.reshape(shape)*(common[1:]-fr).unsqueeze(self.dim)
            out=out-2/self.cell_width(axis)*deriv.permute(inverse)
        if self.source is not None:
            out = out+self.source(self.coords,U,t)
        if self.active_cells is not None:
            out = out.masked_fill(~self.active_dofs, 0)
        return out

    def integral(self,U):
        dims=tuple(range(2*self.dim))
        weighted = U*self.weights[...,None]
        if self.active_cells is not None:
            weighted = weighted.masked_fill(~self.active_dofs, 0)
        if self.nonuniform:
            for axis in range(self.dim):
                weighted = weighted*self.cell_width(axis)/2
            return weighted.sum(dims)
        return weighted.sum(dims)*math.prod(self.h)/2**self.dim

    def norm(self,U):
        volume = (math.prod(b-a for a,b in self.bounds) if self.active_cells is None
                  else self.integral(torch.ones_like(U[..., :1])))
        return (self.integral(U*U)/volume).sqrt()

    def timestep(self,U,cfl=.15):
        if self.speed is None:
            raise ValueError('CFL time step requires speed(U,axis) callback; otherwise use fixed dt')
        if not math.isfinite(cfl) or cfl<=0:
            raise ValueError('CFL must be finite and positive')
        rate=sum(self.speed(U,a)/self.cell_width(a, variables=False) for a in range(self.dim))
        if self.active_cells is not None:
            rate = rate[self.active_cells]
        rate=rate.max().item()
        if not math.isfinite(rate) or rate<0:
            raise ValueError('wave speed must be finite and nonnegative')
        return cfl/((2*self.p+1)*rate) if rate else 1e30
