import unittest
from PIL import Image
from src.mask_crops import label, support, local_labeler, paired_view, native_box
from src.patch_extraction import build_local_views

class CropTests(unittest.TestCase):
    def setUp(self):
        self.a=Image.new("RGB",(1000,800))
        self.b=self.a.copy()
        self.m=Image.new("L",self.a.size)
        self.m.paste(255,(980,780,1000,800))
        self.b.paste("red",(980,780,1000,800))
        self.r=dict(split="train",subtype="edited_photo",mask_type="segm")

    def test_boundary(self):
        for n,v,want in [(0,200,None),(1,201,None),(1,200,1),(250,50176,None),(251,50176,1)]:
            self.assertEqual(label("edited_photo",n,v,trusted=True),want)
        self.assertEqual(label("edited_document",0,10,trusted=True,preserved=True),0)
        self.assertIsNone(label("edited_photo",10,10))
        for t,y in [("generated_document",1),("generated_photo",1),("genuine_scan",0),("genuine_photo",0)]:
            self.assertEqual(label(t,0,1),y)
            self.assertIsNone(label(t,0,0))

    def test_padding(self):
        im=Image.new("RGB",(40,100))
        m=Image.new("L",im.size)
        m.paste(255,(0,0,4,5))
        v=build_local_views(im)[0]
        self.assertEqual(support(m,v),(20,4000))
        self.assertEqual(local_labeler(self.r,v,m,approved=True),1)
        self.assertIsNone(local_labeler(self.r,v,m))
        with self.assertRaises(ValueError):
            support(self.m,v)

    def test_matched_views(self):
        self.assertEqual(native_box(self.m),(776,576,1000,800))
        for arm,expected in [("grid","global"),("mixture","native")]:
            a,b,kind=paired_view(self.a,self.b,self.m,self.r,arm=arm,epoch=0,approved=True)
            self.assertEqual(kind,expected)
            self.assertEqual(a.image.size,(224,224))
            self.assertEqual(a.working_box,b.working_box)
        self.m.paste(255,(600,400,1000,800))
        self.assertEqual(paired_view(self.a,self.b,self.m,self.r,arm="mixture",epoch=1,approved=True)[2],"grid")

    def test_holds(self):
        for mask,kind,ok in [(None,"segm",True),(self.m,"bbox",True),(self.m,"segm",False)]:
            r=dict(self.r,mask_type=kind)
            self.assertEqual(paired_view(self.a,self.b,mask,r,arm="mixture",epoch=0,approved=ok)[2],"global")
        for split in ("val","test","external"):
            with self.assertRaises(ValueError):
                paired_view(self.a,self.b,self.m,dict(self.r,split=split),arm="mixture",epoch=0,approved=True)

if __name__=="__main__":
    unittest.main()
