import glfw
from OpenGL.GL import *
from OpenGL.GLU import *
import numpy as np

class Renderer:
    """Offscreen PyOpenGL Renderer that outputs frames to OpenCV."""
    def __init__(self, width=640, height=480):
        self.width = width
        self.height = height
        
        if not glfw.init():
            raise Exception("GLFW could not be initialized!")

        # Request a hidden window for offscreen rendering
        glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
        self.window = glfw.create_window(width, height, "Offscreen Render", None, None)
        
        if not self.window:
            glfw.terminate()
            raise Exception("GLFW window could not be created!")

        glfw.make_context_current(self.window)
        self.setup_opengl()
        
        # Cube properties
        self.vertices = [
            [-1, -1,  1], [1, -1,  1], [1,  1,  1], [-1,  1,  1],
            [-1, -1, -1], [1, -1, -1], [1,  1, -1], [-1,  1, -1]
        ]
        self.surfaces = [
            (0,1,2,3), (3,2,6,7), (7,6,5,4),
            (4,5,1,0), (1,5,6,2), (4,0,3,7)
        ]
        # Neon / AR style colors
        self.colors = [
            (0.0, 0.8, 1.0), (0.0, 1.0, 0.8), (1.0, 0.2, 0.5), 
            (0.8, 1.0, 0.0), (0.5, 0.2, 1.0), (0.2, 0.5, 1.0)
        ]

    def setup_opengl(self):
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_LIGHTING)
        glEnable(GL_LIGHT0)
        glEnable(GL_COLOR_MATERIAL)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE)
        
        # Bright AR Lighting
        glLightfv(GL_LIGHT0, GL_POSITION,  (10, 10, 10, 1))
        glLightfv(GL_LIGHT0, GL_AMBIENT, (0.5, 0.5, 0.5, 1))
        glLightfv(GL_LIGHT0, GL_DIFFUSE, (0.8, 0.8, 0.8, 1))

    def draw_cube(self):
        # Solid Faces (Semi-transparent)
        glBegin(GL_QUADS)
        for i, surface in enumerate(self.surfaces):
            if i == 0: glNormal3f(0,0,1)
            elif i == 1: glNormal3f(0,1,0)
            elif i == 2: glNormal3f(0,0,-1)
            elif i == 3: glNormal3f(0,-1,0)
            elif i == 4: glNormal3f(1,0,0)
            elif i == 5: glNormal3f(-1,0,0)
            
            c = self.colors[i]
            glColor4f(c[0], c[1], c[2], 0.6) # High transparency for AR feel
            for vertex_index in surface:
                glVertex3fv(self.vertices[vertex_index])
        glEnd()

        # Neon Wireframe Overlay
        glDisable(GL_LIGHTING)
        glColor3f(0.0, 1.0, 1.0) # Cyan wireframe
        glLineWidth(2.5)
        for surface in self.surfaces:
            glBegin(GL_LINE_LOOP)
            for vertex_index in surface:
                glVertex3fv(self.vertices[vertex_index])
            glEnd()
        glEnable(GL_LIGHTING)

    def render_to_numpy(self, rotation_x, rotation_y, zoom):
        """Renders the 3D scene and returns it as an RGBA numpy array."""
        glfw.make_context_current(self.window)
        # Clear with transparent black
        glClearColor(0.0, 0.0, 0.0, 0.0)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        gluPerspective(45, (self.width / self.height), 0.1, 50.0)
        
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        glTranslatef(0.0, 0.0, zoom)
        glRotatef(rotation_x * 60, 1, 0, 0)
        glRotatef(rotation_y * 60, 0, 1, 0)
        
        self.draw_cube()
        
        # Read pixels back to CPU
        glPixelStorei(GL_PACK_ALIGNMENT, 1)
        data = glReadPixels(0, 0, self.width, self.height, GL_RGBA, GL_UNSIGNED_BYTE)
        
        # Convert to numpy array
        image = np.frombuffer(data, dtype=np.uint8).reshape(self.height, self.width, 4)
        
        # OpenGL has origin at bottom-left, OpenCV is top-left
        image = np.flipud(image)
        
        # We don't swap buffers since it's hidden
        glfw.poll_events()
        
        return image

    def cleanup(self):
        glfw.destroy_window(self.window)
        glfw.terminate()
