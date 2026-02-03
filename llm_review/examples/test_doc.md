# Shopping List App Design

## Overview
A simple web app for managing shopping lists. Built with React and a SQLite backend.

## Features
- Users can create multiple lists
- Items have a name, quantity, and category
- Lists can be shared via a unique URL
- Offline support via service workers

## API Endpoints
- GET /lists - fetch all lists
- POST /lists - create a list
- GET /lists/:id - fetch a single list
- PUT /lists/:id/items - add an item

## Data Model
- List: id, name, created_at
- Item: id, list_id, name, quantity

## Deployment
Deploy to AWS Lambda with DynamoDB as the database.
