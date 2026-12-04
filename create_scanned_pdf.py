
import pymupdf

# Open your existing PDF
doc = pymupdf.open("sample.pdf")

# Convert first page into an image
page = doc[0]

pix = page.get_pixmap(
    matrix=pymupdf.Matrix(2, 2),
    alpha=False
)

# Save page as an image
pix.save("scanned_page.png")

doc.close()

# Create a new PDF containing only the image
new_doc = pymupdf.open()

page = new_doc.new_page(
    width=pix.width,
    height=pix.height
)

page.insert_image(
    page.rect,
    filename="scanned_page.png"
)

new_doc.save("scanned_sample.pdf")
new_doc.close()

print("Scanned-style PDF created successfully!")
