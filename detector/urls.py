from django.urls import path
from django.contrib.auth import views as auth_views
from . import views

urlpatterns = [
    path('login/', auth_views.LoginView.as_view(template_name='detector/login.html'), name='login'),
    path('', views.index, name='index'),
    path('register/', views.register, name='register'),
    path('logout/', auth_views.LogoutView.as_view(), name='logout'),
    path('video_feed/', views.video_feed, name='video_feed'),
    path('add_person/', views.add_person, name='add_person'),
    path('system_status/', views.system_status, name='system_status'),
    path('toggle_notifications/', views.toggle_notifications, name='toggle_notifications'),
    path('update_settings/', views.update_settings, name='update_settings'),
    path('alert_history/', views.alert_history, name='alert_history'),
    path('clear_alert_history/', views.clear_alert_history, name='clear_alert_history'),
    path('settings/', views.settings_page, name='settings_page'),
    path('cameras/', views.manage_cameras, name='manage_cameras'),
    path('cameras/add/', views.add_camera, name='add_camera'),
    path('cameras/delete/<int:camera_id>/', views.delete_camera, name='delete_camera'),
    path('alert/delete/<int:alert_id>/', views.delete_alert, name='delete_alert'),
    path('profile/', views.user_profile, name='user_profile'),

    # Face Management
    path('persons/', views.manage_persons, name='manage_persons'),
    path('persons/add/', views.capture_person, name='capture_person'),
    path('persons/save/', views.save_person, name='save_person'),
    path('persons/edit/<int:person_id>/', views.edit_person, name='edit_person'),
    path('persons/delete/<int:person_id>/', views.delete_person, name='delete_person'),
    path('api/capture_frame/', views.api_capture_frame, name='api_capture_frame'),
    path('api/check_quality/', views.api_check_quality, name='api_check_quality'),
]
