# Smart Waste Classifier (Computer Vision + MCP)

## Purpose
An AI agent that looks at a photo of a waste item, identifies its category and tells the user how to dispose of it.

## Features
- Custom image classifier (YOLO11n-cls fine-tuned on TrashNet: cardboard, glass, metal, paper, plastic, trash)
- FastAPI REST backend (`/upload`, `/classify/{image_id}`, `/advice/{category}`)
- MCP server built in n8n with two tools: `classify_waste` and `get_disposal_advice`
- AI agent in n8n acting as MCP client, triggered by a webhook
- Web frontend built with Google AI Studio

## How it works
1. The website uploads the photo to FastAPI and receives an `image_id`.
2. The website sends the question and `image_id` to the n8n webhook.
3. The agent calls the MCP tools, which call the REST API.
4. The answer is returned to the website.

The model classifies one item per image. Photos with several items can give wrong results. Future work: object detection to label each item separately.

## Limitations
TrashNet photos have plain backgrounds, so accuracy is lower on cluttered real-world photos.

## Links
- Live website: https://snap-sort-salvage-guide.lovable.app

## Dataset
TrashNet by Gary Thung and Mindy Yang: https://github.com/garythung/trashnet
