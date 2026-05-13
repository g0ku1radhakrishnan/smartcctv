from django.shortcuts import render, redirect
from django.http import StreamingHttpResponse, JsonResponse
from .camera import VideoCamera
from django.contrib import messages
from .forms import UserRegisterForm
from django.contrib.auth.decorators import login_required, user_passes_test
import uuid
import os
import json
from django.utils import timezone
from datetime import timedelta
from django.core.paginator import Paginator
from django.db.models import Count
from django.db.models.functions import TruncDay
from .models import IntrusionLog, SystemSettings, Camera, Person, PersonPhoto
import base64
from django.core.files.base import ContentFile
import cv2
import numpy as np

# Helper function to check if user is an admin
def is_admin(user):
    return user.is_staff

# KEEP THIS ONE (It has the protection)
@login_required 
def index(request):
    # Fetch data for dashboard
    settings = SystemSettings.get_settings()
    
    # Calculate Quick Stats
    today = timezone.now().replace(hour=0, minute=0, second=0, microsecond=0)
    alerts_today = IntrusionLog.objects.filter(timestamp__gte=today).count()
    total_alerts = IntrusionLog.objects.count()
    
    # Weekly Trends (Dynamic)
    seven_days_ago = today - timedelta(days=6)
    daily_counts = IntrusionLog.objects.filter(
        timestamp__gte=seven_days_ago
    ).annotate(
        day=TruncDay('timestamp')
    ).values('day').annotate(
        count=Count('id')
    ).order_by('day')

    chart_labels = []
    chart_data = []
    
    for i in range(7):
        curr_date = seven_days_ago + timedelta(days=i)
        chart_labels.append(curr_date.strftime('%a'))
        
        day_count = 0
        for item in daily_counts:
            # item['day'] is a datetime object, check dates mapping
            if item['day'].date() == curr_date.date():
                day_count = item['count']
                break
        chart_data.append(day_count)
    
    # Alert history
    recent_alerts = IntrusionLog.objects.order_by('-timestamp')[:5]
    
    # Prepare uptime info
    cam = VideoCamera()
    uptime = cam.get_uptime_hours() if hasattr(cam, 'get_uptime_hours') else 1

    context = {
        'settings': settings,
        'alerts_today': alerts_today,
        'total_alerts': total_alerts,
        'recent_alerts': recent_alerts,
        'uptime_hours': uptime,
        'accuracy_rate': '98.5%', # Hardcoded mock (difficult to compute logically without 2nd source truth)
        'chart_labels': json.dumps(chart_labels),
        'chart_data': json.dumps(chart_data),
    }
    
    # Sync camera to DB settings dynamically if needed, or rely on camera checks
    cam = VideoCamera()
    cam_source = 0
    if settings.active_camera:
        cam_source = int(settings.active_camera.source) if settings.active_camera.source.isdigit() else settings.active_camera.source
        
    cam.update_settings(
        is_armed=settings.is_armed, 
        sensitivity=settings.sensitivity,
        target_phone=settings.primary_phone,
        secondary_phone=settings.secondary_phone,
        alerts_enabled=settings.alerts_enabled,
        active_camera=cam_source,
        camera_id=settings.active_camera.id if settings.active_camera else None
    )
    
    context['cameras'] = Camera.objects.all()

    return render(request, 'detector/index.html', context)

# DELETE the other 'def index(request)' that was below your register function

def register(request):
    if request.method == 'POST':
        form = UserRegisterForm(request.POST)
        if form.is_valid():
            form.save() 
            username = form.cleaned_data.get('username')
            messages.success(request, f'Account created for {username}! You can now login.')
            return redirect('login') 
    else:
        form = UserRegisterForm()
    return render(request, 'detector/register.html', {'form': form})

# This helper function yields frames to the browser
def gen(camera):
    camera.increment_clients()
    try:
        while True:
            frame = camera.get_frame()
            if frame:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n\r\n')
            else:
                # If frame is None (system stopped), break
                break
    except GeneratorExit:
        pass
    finally:
        camera.decrement_clients()

# This function handles the video stream URL
@login_required
def video_feed(request):
    return StreamingHttpResponse(gen(VideoCamera()),
                                 content_type='multipart/x-mixed-replace; boundary=frame')

@login_required 
@user_passes_test(is_admin, login_url='/')
def add_person(request):
    """Old add_person view, redirecting to the new wizard"""
    return redirect('capture_person')

@login_required
def system_status(request):
    """API Endpoint for frontend to check status"""
    cam = VideoCamera()
    return JsonResponse(cam.get_system_status())

@login_required
def toggle_notifications(request):
    if request.method == "POST":
        cam = VideoCamera()
        action = request.POST.get("action")
        
        if action == "pause":
            duration = int(request.POST.get("duration", 300))
            cam.pause_notifications(duration)
            return JsonResponse({"status": "paused", "duration": duration})
        elif action == "resume":
            cam.resume_notifications()
            return JsonResponse({"status": "active"})
            
    return JsonResponse({"error": "Invalid request"}, status=400)

@login_required
def update_settings(request):
    """API endpoint to update SystemSettings"""
    if request.method == "POST":
        settings = SystemSettings.get_settings()
        
        # Handle specific field updates
        if 'is_armed' in request.POST:
            settings.is_armed = request.POST.get('is_armed') == 'true'
        if 'alerts_enabled' in request.POST:
            settings.alerts_enabled = request.POST.get('alerts_enabled') == 'true'
        if 'sensitivity' in request.POST:
            settings.sensitivity = int(request.POST.get('sensitivity'))
        if 'primary_phone' in request.POST:
            settings.primary_phone = request.POST.get('primary_phone')
        if 'secondary_phone' in request.POST:
            settings.secondary_phone = request.POST.get('secondary_phone')
        if 'active_camera' in request.POST:
            try:
                camera_id = int(request.POST.get('active_camera'))
                settings.active_camera = Camera.objects.get(id=camera_id)
            except (ValueError, Camera.DoesNotExist):
                pass
            
        settings.save()
        
        # Propagate changes to the running camera system
        cam = VideoCamera()
        cam_source = 0
        if settings.active_camera:
            cam_source = int(settings.active_camera.source) if settings.active_camera.source.isdigit() else settings.active_camera.source
            
        cam.update_settings(
            is_armed=settings.is_armed, 
            sensitivity=settings.sensitivity, 
            target_phone=settings.primary_phone,
            secondary_phone=settings.secondary_phone,
            alerts_enabled=settings.alerts_enabled,
            active_camera=cam_source,
            camera_id=settings.active_camera.id if settings.active_camera else None
        )
        
        return JsonResponse({"status": "success"})
        
    return JsonResponse({"error": "Invalid request"}, status=400)

@login_required
def alert_history(request):
    alerts_list = IntrusionLog.objects.all().order_by('-timestamp')
    
    # Filtering logic
    camera_id = request.GET.get('camera')
    date_filter = request.GET.get('date')
    
    if camera_id:
        alerts_list = alerts_list.filter(camera_id=camera_id)
    if date_filter:
        # Expected format YYYY-MM-DD
        alerts_list = alerts_list.filter(timestamp__date=date_filter)
        
    paginator = Paginator(alerts_list, 10) # Show 10 alerts per page
    page_number = request.GET.get('page')
    page_obj = paginator.get_page(page_number)
    
    cameras = Camera.objects.all()
    
    return render(request, 'detector/alert_history.html', {
        'page_obj': page_obj, 
        'cameras': cameras,
        'selected_camera': int(camera_id) if camera_id else '',
        'selected_date': date_filter if date_filter else ''
    })

@login_required
def clear_alert_history(request):
    if request.method == 'POST':
        IntrusionLog.objects.all().delete()
        messages.success(request, "All alert history has been cleared.")
        
        # Referer check to return to the same page
        referer = request.META.get('HTTP_REFERER')
        if referer:
            return redirect(referer)
        return redirect('alert_history')
    return redirect('alert_history')

@login_required
def settings_page(request):
    settings = SystemSettings.get_settings()
    return render(request, 'detector/settings_page.html', {'settings': settings})

@login_required
def user_profile(request):
    return render(request, 'detector/user_profile.html', {'user': request.user})

@login_required
def manage_cameras(request):
    cameras = Camera.objects.all()
    return render(request, 'detector/manage_cameras.html', {'cameras': cameras})

@login_required
def add_camera(request):
    if request.method == 'POST':
        name = request.POST.get('name')
        source = request.POST.get('source')
        if name and source:
            Camera.objects.create(name=name, source=source)
            messages.success(request, f"Camera '{name}' added successfully!")
    return redirect('manage_cameras')

@login_required
def delete_camera(request, camera_id):
    if request.method == 'POST':
        try:
            camera = Camera.objects.get(id=camera_id)
            camera.delete()
            messages.success(request, f"Camera '{camera.name}' deleted.")
        except Camera.DoesNotExist:
            messages.error(request, "Camera not found.")
    return redirect('manage_cameras')

@login_required
def delete_alert(request, alert_id):
    if request.method == 'POST':
        try:
            alert = IntrusionLog.objects.get(id=alert_id)
            alert.delete()
            messages.success(request, "Alert deleted.")
        except IntrusionLog.DoesNotExist:
            messages.error(request, "Alert not found.")
            
        referer = request.META.get('HTTP_REFERER')
        if referer:
            return redirect(referer)
    return redirect('alert_history')

@login_required
def manage_persons(request):
    query = request.GET.get('q', '')
    persons = Person.objects.all()
    if query:
        persons = persons.filter(name__icontains=query)
    
    return render(request, 'detector/manage_persons.html', {
        'persons': persons,
        'query': query
    })

@login_required
def capture_person(request):
    """Wizard for capturing 10 photos"""
    return render(request, 'detector/capture_person.html')

@login_required
def api_capture_frame(request):
    cam = VideoCamera()
    with cam.lock:
        if cam.latest_frame_high is not None:
            # Create a copy to avoid modification during encoding
            frame = cam.latest_frame_high.copy()
            ret, buffer = cv2.imencode('.jpg', frame)
            if ret:
                # Return base64 for easy handling in JS
                img_str = base64.b64encode(buffer).decode('utf-8')
                return JsonResponse({"status": "success", "image": img_str})
        else:
            print("[WARN] api_capture_frame: latest_frame_high is NONE")
    
    return JsonResponse({"status": "error", "message": "Camera is active but no frame captured yet. Please wait a moment and try again."}, status=400)

@login_required
def api_check_quality(request):
    """Check if a face is detected in the provided image"""
    if request.method == "POST":
        try:
            data = json.loads(request.body)
            img_data = data.get("image")
            if img_data:
                # Decode base64
                if ';base64,' in img_data:
                    format, imgstr = img_data.split(';base64,')
                else:
                    imgstr = img_data
                
                img_bytes = base64.b64decode(imgstr)
                nparr = np.frombuffer(img_bytes, np.uint8)
                img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                
                cam = VideoCamera()
                if hasattr(cam, 'face_app') and cam.face_app:
                    faces = cam.face_app.get(img)
                    if faces:
                        print(f"[INFO] Quality Check: {len(faces)} face(s) found")
                        return JsonResponse({"status": "success", "faces": len(faces)})
                    else:
                        print("[WARN] Quality Check: No face detected in capture")
                        return JsonResponse({"status": "fail", "message": "No face detected"})
                else:
                    print("[ERROR] Quality Check: face_app NOT LOADED")
                    return JsonResponse({"status": "error", "message": "Recognition engine not ready"}, status=500)
        except Exception as e:
            return JsonResponse({"status": "error", "message": str(e)}, status=400)
                
    return JsonResponse({"status": "error", "message": "Invalid request"}, status=400)

@login_required
def save_person(request):
    """Saves a person with multiple photos"""
    if request.method == "POST":
        try:
            data = json.loads(request.body)
            name = data.get("name")
            relationship = data.get("relationship", "Unknown")
            photos_data = data.get("photos", []) # List of base64 images
            
            if not name or not photos_data:
                return JsonResponse({"status": "error", "message": "Name and photos are required"}, status=400)
                
            person = Person.objects.create(name=name, relationship=relationship)
            
            for i, img_data in enumerate(photos_data):
                if ';base64,' in img_data:
                    format, imgstr = img_data.split(';base64,')
                    ext = format.split('/')[-1]
                else:
                    imgstr = img_data
                    ext = "jpg"
                
                content = ContentFile(base64.b64decode(imgstr), name=f"{name}_{i}.{ext}")
                PersonPhoto.objects.create(person=person, image=content)
            
            # Refresh Camera System
            VideoCamera().load_known_faces()
            
            return JsonResponse({"status": "success", "person_id": person.id})
        except Exception as e:
            return JsonResponse({"status": "error", "message": str(e)}, status=500)
            
    return JsonResponse({"status": "error", "message": "Invalid method"}, status=405)

@login_required
def edit_person(request, person_id):
    try:
        person = Person.objects.get(id=person_id)
    except Person.DoesNotExist:
        messages.error(request, "Person not found")
        return redirect('manage_persons')
        
    if request.method == "POST":
        person.name = request.POST.get("name", person.name)
        person.relationship = request.POST.get("relationship", person.relationship)
        person.save()
        
        # Check for photo deletions
        delete_photos = request.POST.getlist("delete_photos[]")
        if delete_photos:
            PersonPhoto.objects.filter(id__in=delete_photos, person=person).delete()
            
        messages.success(request, f"Updated {person.name} successfully")
        VideoCamera().load_known_faces()
        return redirect('manage_persons')
        
    return render(request, 'detector/edit_person.html', {'person': person})

@login_required
def delete_person(request, person_id):
    if request.method == "POST":
        try:
            person = Person.objects.get(id=person_id)
            name = person.name
            person.delete() # Also deletes associated photos due to CASCADE
            messages.success(request, f"Deleted {name} and all associated photos.")
            VideoCamera().load_known_faces()
        except Person.DoesNotExist:
            messages.error(request, "Person not found.")
            
    return redirect('manage_persons')
