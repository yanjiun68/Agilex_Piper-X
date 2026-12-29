"""Original print for a miniature Koko Krunch training carton."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def print_carton(path):
    rng = np.random.default_rng(31)
    y,x = np.mgrid[:890,:700]
    glow = np.exp(-((x-350)**2+(y-465)**2)/115000)
    rays = np.sin(26*np.arctan2(y-465,x-350))
    base = np.array([61,23,16])+(glow*(1+.09*rays))[:,:,None]*[151,75,13]
    image = Image.fromarray(base.astype('uint8'))
    pen = ImageDraw.Draw(image)

    def text(pos, value, size, color, stroke=0, outline='#502113'):
        font = ImageFont.truetype('DejaVuSans-Bold.ttf',size)
        pen.text(pos,value,fill=color,font=font,anchor='mm',
                 stroke_width=stroke,stroke_fill=outline)

    pen.ellipse((-550,-190,1280,143),'#f3ca3b')
    pen.ellipse((-550,-199,1280,134),'#098144')
    text((120,60),'Nestlé',51,'white')
    text((512,57),'WHOLE GRAIN',30,'#fff6ba')
    for title,h,size in [('KOKO',220,132),('KRUNCH',337,120)]:
        text((354,h+10),title,size,'#482615',12)
        text((350,h),title,size,'#773411',10,'#fff1b9')
        text((350,h),title,size,'#ffcd32',5)
    text((350,437),'CHOCOLATE BREAKFAST CEREAL',28,'white')
    pen.ellipse((61,512,639,839),'#85261d')
    pen.ellipse((62,480,638,819),'#d74628')
    pen.ellipse((55,475,645,745),'white')
    pen.ellipse((71,488,629,730),'#f6e5cf')
    for i in range(145):
        a = rng.uniform(0,2*np.pi)
        r = np.sqrt(rng.random())
        u,v = int(350+238*r*np.cos(a)),int(603+91*r*np.sin(a))
        for dx,dy,b in [(-20,-15,12),(20,-15,12),(0,0,26)]:
            for j,c in enumerate(('#481c0e','#733215','#9e5022','#b46a37')):
                w = b*(1-j*.23)
                cx,cy = u+dx-j*2,v+dy-j*2
                pen.ellipse((cx-w,cy-.8*w,cx+w,cy+.8*w),c)
        for dx in (-10,10):
            pen.ellipse((u+dx-3,v-7,u+dx+3,v-1),'#50220f')
        pen.ellipse((u-5,v,u+5,v+6),'#50220f')
    text((350,774),'KOKO KRUNCH',35,'#fff5d6')
    text((350,854),'30.6 g    •    WHOLE GRAIN WHEAT',23,'#fff4c5')
    image.save(path)
